"""A pass of Qwen4 that never stops the GPU to ask which experts a layer chose.

The GPU gets all the layers at once. At each it writes the experts it wants into
memory it shares with the CPU, and waits there for their places; the CPU finds
them, or reads them from the SSD, meanwhile. The idea is that of dotori
(github.com/sciencemj/dotori, MIT), with our kernels, cache and checks. The
arithmetic is that of qmv(), so the bits are the same.

Every word in the box carries the number of the pass, so neither side can take
an old one for an answer, in whatever order they arrive. The GPU gives up after
less than a second: the pass is then made again with a stop at each layer."""
from functools import lru_cache
import time

import mlx.core as mx
import numpy as np

from .qmv import _Q4_MANY, _Q6_MANY

LAYERS = 40
ROWS = 4                # eight experts per token, 32 words in each box section
BLOCKS = 26             # buffers a kernel may take, besides its four others
ROW = 96                # words of the box for a layer: asked, answered, guessed
ANSWER, GUESS = 32, 64
CLEAR = 0.1             # how far above the ninth a guess must be to be read ahead
LOST = LAYERS*ROW       # the word that holds the number of a pass given up
PATIENCE = 4_000_000    # looks at the box before the GPU gives up, about 0.8 s
AHEAD = 2               # layers handed over beyond the one being answered
SIZES = {'Q4_K': 144, 'Q6_K': 210}


class Lost(Exception):
    """The GPU gave up waiting, or never asked."""


class Banks:
    """Memory for the experts of every layer, in blocks of `per` places. A block
    is one buffer: a kernel can pick any expert in it, and it can be given back
    alone. Places are filled again and again, with no copy and no new memory."""

    def __init__(self, layout, target):
        self.layout = layout
        self.sizes = [sum(s[-1] for s in layer) for layer in layout]
        most = min(256, max(8*ROWS, (target-(5 << 29))//LAYERS//min(self.sizes)))
        self.per = max(4, -(-most//BLOCKS))
        self.blocks = [{} for _ in layout]      # number: first bytes of its buffer
        self.views = [{} for _ in layout]       # place: its three matrices
        self.empty = [[] for _ in layout]
        self.place = [{} for _ in layout]       # expert: place
        self.given = [None]*len(layout)         # what the kernels get
        self.bytes = 0

    def room(self, i):
        return len(self.blocks[i])*self.per

    def block(self, i):
        """Bytes of a block of layer i."""
        return self.per*self.sizes[i]

    def grow(self, i):
        """One more block. Never while the GPU waits for the CPU: it would
        have to finish first."""
        n = next((n for n in range(BLOCKS) if n not in self.blocks[i]), None)
        if n is None:
            return False
        buffer, whole = mx.zeros((self.block(i),), mx.uint8), self.sizes[i]
        views = {}
        for p in range(self.per):
            at, parts = p*whole, []
            for spec in self.layout[i]:
                parts.append(buffer[at:at+spec[-1]])
                at += spec[-1]
            views[n*self.per+p] = tuple(parts)
        # A few bytes stand for the block. A kernel gets the whole buffer either
        # way, but MLX counts the bytes it is given and would cut the work short.
        head = buffer[:64]
        mx.eval(buffer, head, list(views.values()))
        self.blocks[i][n] = head
        self._list(i)
        self.views[i].update(views)
        self.empty[i] += views
        self.bytes += self.block(i)
        return True

    def _list(self, i):
        some = next(iter(self.blocks[i].values()), None)
        self.given[i] = [self.blocks[i].get(n, some) for n in range(BLOCKS)]

    def drop(self, i, n):
        """Give back block n of layer i. Returns the experts that were in it."""
        gone = [e for e, p in self.place[i].items() if p//self.per == n]
        for e in gone:
            del self.place[i][e]
        del self.blocks[i][n]
        self._list(i)
        self.bytes -= self.block(i)
        self.empty[i] = [p for p in self.empty[i] if p//self.per != n]
        for p in range(n*self.per, (n+1)*self.per):
            del self.views[i][p]
        return gone

    def take(self, i, expert):
        """An empty place for the expert."""
        self.place[i][expert] = p = self.empty[i].pop()
        return self.views[i][p]

    def leave(self, i, expert):
        self.empty[i].append(self.place[i].pop(expert))


# ---- the GPU's side

# The scope that reaches the CPU is not in Apple's documents; MLX has it for
# its own fences between CPU and GPU.
_HEADER = """
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
#endif
#define SEEN metal::atomic_thread_fence(metal::mem_flags::mem_device, \\
    metal::memory_order_seq_cst, static_cast<metal::thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__))
"""
_BOX = f"""
volatile coherent(system) device uint* all = (volatile coherent(system) device uint*)box;
volatile coherent(system) device uint* row = all + layer[0]*{ROW};
"""
_ONE = dict(grid=(1, 1, 1), threadgroup=(1, 1, 1))


@lru_cache(maxsize=1)
def _ask():
    return mx.fast.metal_kernel(name="orion_ask", input_names=["box", "turn", "layer", "ids"],
        output_names=["done"], header=_HEADER, source=_BOX+"""
        for (uint i=0; i<turn[1]; i++) row[i] = turn[0]<<10 | uint(ids[i]);
        SEEN; done[0] = 0;""")


@lru_cache(maxsize=1)
def _wait():
    return mx.fast.metal_kernel(name="orion_wait", input_names=["box", "turn", "layer", "done", "told"],
        output_names=["places"], header=_HEADER, source=_BOX+f"""
        uint left = {PATIENCE};
        for (uint i=0; i<turn[1]; i++) {{
            uint word = 0;
            while (left) {{
                SEEN;
                word = row[{ANSWER}+i];
                if (word>>10 == turn[0]) break;
                left = all[{LOST}] == turn[0] ? 0 : left-1;
            }}
            places[i] = left ? word & 1023 : 0;
        }}
        SEEN;
        if (!left) {{ all[{LOST}] = turn[0]; SEEN; }}""")


@lru_cache(maxsize=1)
def _swish():
    """x*sigmoid(x) of every FP16 number, as MLX computes it: a kernel of ours
    would round one in five differently (results/margine-26dec/esperti_fusi.py)."""
    x = mx.array(np.arange(65536, dtype=np.uint16)).view(mx.float16)
    table = x*mx.sigmoid(x)
    mx.eval(table)
    return table


@lru_cache(maxsize=1)
def _tell():
    """The experts of the next layer that stand clear of the ninth."""
    return mx.fast.metal_kernel(name="orion_tell", input_names=["box", "turn", "layer", "scores"],
        output_names=["told"], header=_HEADER, source=_BOX+f"""
        for (uint r=0; r<turn[1]/8; r++) {{
            float best[9]; uint ids[9];
            for (uint k=0; k<9; k++) {{ best[k] = -INFINITY; ids[k] = 0; }}
            for (uint e=0; e<256; e++) {{
                float s = scores[r*256+e];
                if (!(s > best[8])) continue;
                uint k = 8;
                for (; k>0 && s > best[k-1]; k--) {{ best[k] = best[k-1]; ids[k] = ids[k-1]; }}
                best[k] = s; ids[k] = e;
            }}
            for (uint k=0; k<8; k++)
                row[{GUESS}+r*8+k] = turn[0]<<10 | (best[k] > best[8]+{CLEAR}f ? ids[k] : 1023);
        }}
        SEEN; told[0] = 0;""")


def _product(kind, width, w, out):
    """The row of qmm() for one input vector, which starts at x[at]."""
    body = {'Q4_K': _Q4_MANY, 'Q6_K': _Q6_MANY}[kind].replace("COUNT", "1").replace("n*WIDTH", "at")
    return f"""{{
        float sum[1] = {{0}};
        for(uint block=0; block<{width//256}; ++block) {{
            auto p={w}+(row*{width//256}+block)*{SIZES[kind]};
            {body}
        }}
        {out}=half(simd_sum(sum[0]));
    }}"""


def _expert(per, whole):
    """The bytes of the expert that serves this unit."""
    cases = "".join(f"case {n}: expert=b{n}; break;" for n in range(1, BLOCKS))
    return f"""
        auto expert=b0;
        switch(places[unit]/{per}) {{ {cases} }}
        expert += size_t(places[unit]%{per})*{whole};"""


_NAMES = [f"b{n}" for n in range(BLOCKS)]


@lru_cache(maxsize=None)
def _open(gate, up, per, whole):
    """gate and up of expert places[u] on row u/8 of x, and their activation."""
    return mx.fast.metal_kernel(name=f"orion_open_{gate}_{up}_{per}_{whole}",
        input_names=["x", "places", "table", *_NAMES], output_names=["y"], source=f"""
        uint all=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        uint unit=all/512, row=all%512, at=unit/8*2048;
        {_expert(per, whole)}
        half gate, up;
        {_product(gate, 2048, 'expert', 'gate')}
        {_product(up, 2048, f'(expert+{512*8*SIZES[gate]})', 'up')}
        if(lane==0) y[all]=table[as_type<ushort>(gate)]*up;""")


@lru_cache(maxsize=None)
def _close(kind, start, per, whole):
    return mx.fast.metal_kernel(name=f"orion_close_{kind}_{start}_{per}_{whole}",
        input_names=["x", "places", *_NAMES], output_names=["y"], source=f"""
        uint all=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        uint unit=all/2048, row=all%2048, at=unit*512;
        {_expert(per, whole)}
        half down;
        {_product(kind, 512, f'(expert+{start})', 'down')}
        if(lane==0) y[all]=down;""")


def experts(x, places, banks, i):
    """The outputs (rows, 8, 2048) of the experts of layer i at `places`."""
    n, layout, whole = places.size, banks.layout[i], banks.sizes[i]
    given = banks.given[i]
    kinds = [spec[1] for spec in layout]
    middle, = _open(*kinds[:2], banks.per, whole)(inputs=[x, places, _swish(), *given],
        grid=(n*512*32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(n, 512)], output_dtypes=[mx.float16])
    y, = _close(kinds[2], layout[0][-1]+layout[1][-1], banks.per, whole)(inputs=[middle, places, *given],
        grid=(n*2048*32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(n//8, 8, 2048)], output_dtypes=[mx.float16])
    return y


# ---- the CPU's side

class Flow:
    """Asks for the experts of an ExpertCache with banks, and answers."""

    def __init__(self, cache):
        self.cache = cache
        self.box = mx.zeros((LOST+1,), mx.uint32)
        self.layers = [mx.array([i], mx.uint32) for i in range(LAYERS)]
        mx.eval(self.box, self.layers)
        self.words = np.asarray(self.box)
        self.turn, self.open, self.rows, self.guessed = 0, [], 0, None
        self.warm = False

    def begin(self, rows):
        if not 1 <= rows <= ROWS:
            raise ValueError("Too many or too few rows for the expert mailbox")
        if not self.warm:
            self._compile()
        self.turn = self.turn % 0x3FFFFE + 1
        self.rows, self.open, self.guessed = rows, [], None
        self.now = mx.array([self.turn, 8*rows], mx.uint32)

    def _compile(self):
        """Every kernel once: the first use takes long, and must not come while
        the GPU waits."""
        banks, seen = self.cache.banks, set()
        x, places = mx.zeros((1, 2048), mx.float16), mx.zeros((8,), mx.uint32)
        self.words[ANSWER:ANSWER+8] = 0x3FFFFF << 10
        now = mx.array([0x3FFFFF, 8], mx.uint32)
        mx.eval(self._places(now, 0, places, mx.zeros((1, 256))))
        for i, layout in enumerate(banks.layout):
            kinds = tuple(spec[1] for spec in layout)
            if kinds not in seen:
                seen.add(kinds)
                first = min(banks.blocks[i])*banks.per
                mx.eval(experts(x, places+first, banks, i))
        self.warm = True

    def _places(self, now, i, ids, scores=None):
        done, = _ask()(inputs=[self.box, now, self.layers[i], ids],
                       output_shapes=[(1,)], output_dtypes=[mx.uint32], **_ONE)
        told = done if scores is None else _tell()(inputs=[self.box, now, self.layers[i], scores],
            output_shapes=[(1,)], output_dtypes=[mx.uint32], **_ONE)[0]
        return _wait()(inputs=[self.box, now, self.layers[i], done, told],
                       output_shapes=[(ids.size,)], output_dtypes=[mx.uint32], **_ONE)[0]

    def ask(self, i, x, ids, prob, scores=None):
        """The weighed sum of the experts layer i chose for each row of x.
        `scores`: what each expert of the next layer seems worth by now."""
        places = self._places(self.now, i, ids.reshape(-1).astype(mx.uint32), scores)
        self.open.append(i)
        return mx.sum(experts(x, places, self.cache.banks, i)*prob[:, :, None], axis=1)

    def poll(self):
        """Answer the oldest question if the GPU has asked it already."""
        if self.open:
            self._look()
            i = self.open[0]
            if (self.words[i*ROW:i*ROW+8*self.rows] >> 10 == self.turn).all():
                self.serve(len(self.open)-1)

    def serve(self, leave=0):
        """Answer the oldest questions until `leave` are open. To call before
        anything that waits for the GPU, or both would wait."""
        while len(self.open) > leave:
            i, n = self.open.pop(0), 8*self.rows
            asked, since = self.words[i*ROW:i*ROW+n], None
            while True:
                words = asked.copy()
                if (words >> 10 == self.turn).all():
                    break
                self._look()
                time.sleep(0)       # the readers and other threads go on
                since = since or time.perf_counter()
                if self.words[LOST] == self.turn or time.perf_counter()-since > 5:
                    raise Lost
            rows = [tuple(r) for r in (words & 1023).reshape(self.rows, 8).tolist()]
            self.guessed = None     # too late for a guess about this one
            _, missing = self.cache.active_rows(i, rows)
            self.guessed = i if i+1 < LAYERS else None
            # Even the first missing expert can take longer than the
            # prediction. Start the next layer while this read is in flight.
            self._look()
            for _ in missing:
                if self.guessed is not None:
                    self._look()
            place = self.cache.banks.place[i]
            self.words[i*ROW+ANSWER:i*ROW+ANSWER+n] = [self.turn << 10 | place[e] for r in rows for e in r]

    def _look(self):
        """Start to read what the GPU guessed for the layer after."""
        i = self.guessed
        if i is None:
            return
        words = self.words[i*ROW+GUESS:i*ROW+GUESS+8*self.rows].copy()
        if (words >> 10 == self.turn).all():
            self.guessed = None
            self.cache.expect(i+1, [e for e in (words & 1023).tolist() if e < 256], self.rows)

    def release(self):
        """After an error: the GPU stops waiting, and ends."""
        self.words[LOST] = self.turn
        mx.synchronize()

    def check(self):
        """Once the GPU is done: did it get every answer?"""
        if self.words[LOST] == self.turn:
            raise Lost
