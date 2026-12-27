"""Small compressed GPU copy of long-context Orion mixed KV records."""
from functools import lru_cache

import mlx.core as mx
import numpy as np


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
                                input_names=['indices','bank','hot','key','value','limits'],
                                output_names=['k','v'],source=source)


class MixedMirror:
    """Optional copy. The scratch file is still authoritative on overflow."""
    def __init__(self, cache):
        self.cache = cache
        store = cache.store
        self.n = min(cache.cold_count(cache.context), (384 << 20) // (15488 * store.layers))
        if (store.shape != (2,2,32,256) or store.bits != 'mixed'
                or store.payload_bytes != 15488 or not self.n):
            raise ValueError('Layout non compatibile con lo specchio KV')
        self.packed = [None]*store.layers
        self.used = [0]*store.layers
        self.calls = 0

    def append(self, layer, page, payload):
        if page >= self.n:
            return  # The file owns the tail. A rewind can reuse the mirrored prefix.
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

    def gather(self, layer, key, value, indices):
        pos = self.cache.positions[layer]
        cold = self.cache.cold_count(pos)
        if (self.used[layer] != cold or indices.shape[0]!=1 or key.shape!=(1,2,256)
                or key.shape!=value.shape or key.dtype!=mx.float16 or value.dtype!=mx.float16):
            raise ValueError('Stato QSA non valido')
        if not isinstance(self.packed[layer], mx.array):
            self.packed[layer] = mx.array(self.packed[layer])
        count = indices.size
        mixed = _kernel()(inputs=[indices.astype(mx.int32),self.packed[layer],
                                  mx.array(self.cache.hot[layer]),key,value,
                                  mx.array([pos,cold,self.cache.slots],mx.int32)],
                          output_shapes=[(count,2,256)]*2, output_dtypes=[mx.float16]*2,
                          grid=(count*512,1,1),threadgroup=(256,1,1))
        self.calls += 1
        return mixed

    def close(self):
        self.packed.clear()
        self.cache = None
