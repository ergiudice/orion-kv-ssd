"""Compressed GPU copy of the KV pages, as large as SIZE. A conversation that
fits is all here. A longer one has here the pages its attention asked for last,
and the others stay in the file: from one token to the next most of them are
the same, whatever the length."""
from functools import lru_cache

import mlx.core as mx
import numpy as np

SIZE = 384 << 20


@lru_cache(maxsize=1)
def _kernel():
    # Fixed record for K4, V2, V8 upgrades. Read only the selected components.
    source = """
    uint t=thread_position_in_grid.x, row=t/512, d=t%512;
    int pos=indices[row];
    if (pos<0 || pos>limits[0]) {k[t]=0; v[t]=0; return;}
    if (pos==limits[0]) {k[t]=key[d];v[t]=value[d];return;}
    uint page=uint(pos)/32, ix=(d/256)*8192+(uint(pos)%32)*256+d%256;
    if(page>=uint(limits[1])){
        uint start=(page%uint(limits[2]))*32768;
        k[t]=hot[start+ix]; v[t]=hot[start+16384+ix];return;
    }
    if(limits[3]) page=uint(table[page]);
    auto p=bank+page*15488;
    auto h=reinterpret_cast<device const half*>(p);
    uint g=ix/64;
    half code=half((p[ix/2]>>(4*(ix%2)))&15);
    k[t]=code*h[4096+g]+h[4352+g];
    auto upgrades=reinterpret_cast<device const uint*>(p+14336);
    int slot=-1;
    for(int j=0;j<16;++j) if(upgrades[j]==g)slot=j;
    if(slot>=0){
        half upgraded=half(p[14400+64*slot+ix%64]);
        v[t]=upgraded*h[7712+slot]+h[7728+slot];
    } else {
        half q=half((p[9216+ix/4]>>(2*(ix%4)))&3);
        v[t]=q*h[6656+g]+h[6912+g];
    }
    """
    return mx.fast.metal_kernel(name='orion_mixed_qsa',
                                input_names=['indices','bank','hot','key','value','limits','table'],
                                output_names=['k','v'],source=source)


class MixedMirror:
    """Optional copy. The scratch file is still authoritative on overflow."""
    def __init__(self, cache):
        self.cache = cache
        store = cache.store
        self.n = min(cache.cold_count(cache.context), SIZE // (15488 * store.layers))
        if (store.shape != (2,2,32,256) or store.bits != 'mixed'
                or store.payload_bytes != 15488 or not self.n):
            raise ValueError('Layout non compatibile con lo specchio KV')
        self.packed = [None]*store.layers
        self.used = [0]*store.layers
        # Past n pages, by layer: where each page is (or -1), what each place
        # holds and when it was last asked for. None while page p is at p.
        self.places = [None]*store.layers
        self.reader = [None]*store.layers   # the last attention that read the copy
        self.calls = self.asked = self.missed = 0

    def serves(self, pos):
        return self.cache.cold_count(pos) > 0

    def append(self, layer, page, payload):
        if page >= self.n or self.places[layer] is not None or self.used[layer] < page:
            return  # The file has it. gather() brings it here if it is asked for.
        if self.used[layer] != page or len(payload) != 15488:
            raise ValueError('Cache compressa non allineata')
        row = np.frombuffer(payload, np.uint8)
        bank = self.packed[layer]
        if bank is None or page == len(bank):
            # In small steps: what is not used yet takes the place of experts.
            grown = np.zeros((min(self.n, page + max(16, page // 8)), 15488), np.uint8)
            if bank is not None:
                grown[:page] = np.asarray(bank)
            self.packed[layer] = bank = grown
        if isinstance(bank, mx.array):
            bank[page] = mx.array(row)
        else:
            bank[page] = row
        self.used[layer] += 1

    def rewind(self, cold):
        """The conversation goes back to `cold` pages: forget the later ones."""
        for layer, places in enumerate(self.places):
            if places is None:
                self.used[layer] = min(self.used[layer], cold)
                continue
            where, owner, last = places
            gone = np.flatnonzero(owner >= cold)
            where[owner[gone]] = owner[gone] = -1
            last[gone] = 0

    def _bring(self, layer, cold, pages):
        """The cold `pages` a gather needs, all in the copy. Returns where each
        page of the layer is."""
        if self.places[layer] is None:
            bank, n = self.packed[layer], self.used[layer]
            if bank is None or len(bank) < self.n:
                whole = mx.zeros((self.n, 15488), mx.uint8)
                mx.eval(whole)
                if bank is not None:
                    np.asarray(whole)[:n] = np.asarray(bank)[:n]
                self.packed[layer] = whole
            where, owner = np.full(max(2*self.n, cold), -1, np.int32), np.full(self.n, -1, np.int64)
            where[:n] = owner[:n] = np.arange(n)
            self.places[layer] = where, owner, np.zeros(self.n, np.int64)
        where, owner, last = self.places[layer]
        if cold > len(where):
            where = np.concatenate([where, np.full(max(cold, 2*len(where))-len(where), -1, np.int32)])
            self.places[layer] = where, owner, last
        there = where[pages]
        missing = pages[there < 0]
        self.asked += len(pages)
        self.missed += len(missing)
        last[there[there >= 0]] = self.calls+1
        if len(missing):
            if self.reader[layer] is not None:
                mx.eval(self.reader[layer])     # it may still be reading these places
            free = np.argpartition(last, len(missing)-1)[:len(missing)]
            old = owner[free]
            where[old[old >= 0]] = -1
            bank = np.asarray(self.packed[layer])
            for place, payload in zip(free, self.cache.payloads(layer, missing.tolist(), merge=True), strict=True):
                bank[place] = np.frombuffer(payload, np.uint8)
            where[missing], owner[free], last[free] = free, missing, self.calls+1
        self.reader[layer] = None
        return where[:cold]

    def gather(self, layer, key, value, indices):
        pos = self.cache.positions[layer]
        cold = self.cache.cold_count(pos)
        if (indices.shape[0]!=1 or key.shape!=(1,2,256)
                or key.shape!=value.shape or key.dtype!=mx.float16 or value.dtype!=mx.float16):
            raise ValueError('Stato QSA non valido')
        moved = self.places[layer] is not None or self.used[layer] != cold
        table = np.zeros(1, np.int32)
        if moved:
            ids = np.asarray(indices).ravel()
            pages = np.unique(ids[(ids >= 0) & (ids < cold*32)] // 32)
            if len(pages) > self.n:
                raise BufferError('Troppe pagine KV per lo specchio')
            table = self._bring(layer, cold, pages)
        if not isinstance(self.packed[layer], mx.array):
            self.packed[layer] = mx.array(self.packed[layer])
        count = indices.size
        mixed = _kernel()(inputs=[indices.astype(mx.int32),self.packed[layer],
                                  mx.array(self.cache.hot[layer]),key,value,
                                  mx.array([pos,cold,self.cache.slots,int(moved)],mx.int32),
                                  mx.array(table)],
                          output_shapes=[(count,2,256)]*2, output_dtypes=[mx.float16]*2,
                          grid=(count*512,1,1),threadgroup=(256,1,1))
        self.calls += 1
        return mixed

    def close(self):
        self.packed.clear()
        self.reader.clear()
        self.cache = None
