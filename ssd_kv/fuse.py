"""The common parts of a Qwen4 layer in a few GPU passes, for the rows of an answer.

The matrices that mix the four streams stay in memory at 8 bits instead of 16:
groups of 64 numbers with one FP16 scale. Every row goes through the same
sequence of sums whatever the number of rows, so a token gets the same bits
alone or with the proposals of a draft."""
from functools import lru_cache

import mlx.core as mx

from .flow import SIZES, _swish
from .qmv import _Q4_MANY, _Q6_MANY

GROUP = 64
ROWS = 8        # rows a kernel takes together: with many more a GPU thread runs out of registers


def _grouped(f):
    """f for any number of rows of x, ROWS at a time."""
    def run(x, *rest):
        if len(x) <= ROWS:
            return f(x, *rest)
        parts = [f(x[r:r+ROWS], *rest) for r in range(0, len(x), ROWS)]
        return mx.concatenate(parts) if isinstance(parts[0], mx.array) else tuple(map(mx.concatenate, zip(*parts)))
    return run


def pack8(w):
    """(rows, columns) as bytes: the int8 numbers, then one FP16 scale a group."""
    g = w.astype(mx.float32).reshape(-1, GROUP)
    scale = (mx.max(mx.abs(g), axis=1, keepdims=True)/127).astype(mx.float16)
    wide = scale.astype(mx.float32)
    q = mx.where(wide > 0, mx.clip(mx.round(g/mx.where(wide > 0, wide, 1)), -127, 127), 0).astype(mx.int8)
    packed = mx.concatenate([q.reshape(-1).view(mx.uint8), scale.reshape(-1).view(mx.uint8)])
    mx.eval(packed)
    return packed


def expand8(packed, shape):
    n = shape[0]*shape[1]
    q = packed[:n].view(mx.int8).reshape(-1, GROUP).astype(mx.float32)
    return (q*packed[n:].view(mx.float16)[:, None].astype(mx.float32)).astype(mx.float16).reshape(shape)


def bytes8(shape):
    n = shape[0]*shape[1]
    return n+n//GROUP*2


@lru_cache(maxsize=None)
def _down(rows):
    """Row r of `down` by each normalized stream; row 260 is the square of the stream."""
    return mx.fast.metal_kernel(name=f"orion_mix_down_{rows}", input_names=["x", "scale", "w"],
        output_names=["y"], source=f"""
        uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        float4 sum[{rows}];
        for(uint n=0; n<{rows}; ++n) sum[n]=0;
        if(row==260) {{
            for(uint n=0; n<{rows}; ++n) for(uint s=0; s<4; ++s) {{
                auto v=reinterpret_cast<device const half4*>(x+(n*4+s)*2048+lane*64);
                float t=0;
                for(uint k=0; k<16; ++k) {{ float4 a=float4(v[k]); t+=dot(a,a); }}
                sum[n][s]=t;
            }}
        }} else for(uint s=0; s<4; ++s) {{
            uint at=row*8192+s*2048+lane*64;
            auto q=reinterpret_cast<device const char4*>(w+at);
            float d=reinterpret_cast<device const half*>(w+{260*8192})[at/64];
            auto f=reinterpret_cast<device const float4*>(scale+s*2048+lane*64);
            float t[{rows}]={{0}};
            for(uint k=0; k<16; ++k) {{
                float4 a=float4(q[k])*f[k];
                for(uint n=0; n<{rows}; ++n)
                    t[n]+=dot(a,float4(reinterpret_cast<device const half4*>(x+(n*4+s)*2048+lane*64)[k]));
            }}
            for(uint n=0; n<{rows}; ++n) sum[n][s]=t[n]*d;
        }}
        for(uint n=0; n<{rows}; ++n) {{
            float4 all=simd_sum(sum[n]);
            if(lane==0) for(uint s=0; s<4; ++s) y[(n*261+row)*4+s]=all[s];
        }}""")


_ACT = """
    uint n=thread_position_in_grid.x/264, k=thread_position_in_grid.x%264;
    auto p=reinterpret_cast<device const float4*>(y)+n*261;
    float4 inv=1/sqrt(p[260]/2048+1e-6f);
    if(k<260) {
        float v=dot(p[k],inv)*.25f;
        act[n*264+k] = k<256 ? v/(1+exp(-v)) : 2/(1+exp(-v));
    } else act[n*264+k]=inv[k-260];
"""
_act = None


@lru_cache(maxsize=None)
def _up(rows):
    return mx.fast.metal_kernel(name=f"orion_mix_up_{rows}", input_names=["x", "scale", "w", "act"],
        output_names=["h"], source=f"""
        uint j=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        float4 sum[{rows}];
        for(uint n=0; n<{rows}; ++n) sum[n]=0;
        for(uint s=0; s<4; ++s) {{
            uint at=(s*2048+j)*256+lane*8;
            auto q=reinterpret_cast<device const char4*>(w+at);
            float d=reinterpret_cast<device const half*>(w+{8192*256})[at/64];
            float4 a=float4(q[0])*d, b=float4(q[1])*d;
            for(uint n=0; n<{rows}; ++n) {{
                auto v=reinterpret_cast<device const float4*>(act+n*264+lane*8);
                sum[n][s]=dot(a,v[0])+dot(b,v[1]);
            }}
        }}
        for(uint n=0; n<{rows}; ++n) {{
            float4 gate=simd_sum(sum[n]);
            if(lane==0) {{
                float4 v;
                for(uint s=0; s<4; ++s) v[s]=float(x[(n*4+s)*2048+j])*scale[s*2048+j]*act[n*264+260+s];
                h[n*2048+j]=half(dot(v/(1+exp(-gate)),float4(.25f)));
            }}
        }}""")


@_grouped
def mix(x, scale, down, up):
    """qwen4.mix for the rows of x (n, 4, 2048): the merged stream, and how much of
    what comes next goes to each of the four."""
    global _act
    if _act is None:
        _act = mx.fast.metal_kernel(name="orion_mix_act", input_names=["y"], output_names=["act"], source=_ACT)
    n = len(x)
    if x.dtype != mx.float16 or scale.dtype != mx.float32:
        raise ValueError("Dimensioni non valide per il mescolatore")
    y, = _down(n)(inputs=[x, scale, down], grid=(261*32, 1, 1), threadgroup=(128, 1, 1),
                  output_shapes=[(n, 261, 4)], output_dtypes=[mx.float32])
    act, = _act(inputs=[y], grid=(n*264, 1, 1), threadgroup=(66, 1, 1),
                output_shapes=[(n, 264)], output_dtypes=[mx.float32])
    h, = _up(n)(inputs=[x, scale, up, act], grid=(2048*32, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(n, 2048)], output_dtypes=[mx.float16])
    return h, act[:, 256:260].astype(mx.float16)[..., None]


@lru_cache(maxsize=None)
def _router(rows):
    return mx.fast.metal_kernel(name=f"orion_router_{rows}", input_names=["x", "w"], output_names=["y"], source=f"""
        uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        auto f=reinterpret_cast<device const float4*>(w+row*2048+lane*64);
        float t[{rows}]={{0}};
        for(uint k=0; k<16; ++k) for(uint n=0; n<{rows}; ++n)
            t[n]+=dot(f[k],float4(reinterpret_cast<device const half4*>(x+n*2048+lane*64)[k]));
        for(uint n=0; n<{rows}; ++n) {{ float s=simd_sum(t[n]); if(lane==0) y[n*256+row]=s; }}""")


@_grouped
def router(x, w):
    return _router(len(x))(inputs=[x, w], grid=(256*32, 1, 1), threadgroup=(128, 1, 1),
                           output_shapes=[(len(x), 256)], output_dtypes=[mx.float32])[0]


_best = None


def best(scores):
    """The eight experts of each row, best first, and their weights."""
    global _best
    if _best is None:
        _best = mx.fast.metal_kernel(name="orion_best", input_names=["y"], output_names=["ids", "prob"], source="""
            uint r=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
            float s[8]; for(uint k=0; k<8; ++k) s[k]=y[r*256+lane*8+k];
            float top[8], all=0; uint who[8];
            for(uint k=0; k<8; ++k) {
                float m=s[0]; uint at=0;
                for(uint j=1; j<8; ++j) if(s[j]>m) { m=s[j]; at=j; }
                float most=simd_max(m);
                uint e=simd_min(m==most ? lane*8+at : 9999u);
                if(e/8==lane) s[e%8]=-INFINITY;
                top[k]=most; who[k]=e;
            }
            for(uint k=0; k<8; ++k) all+=exp(top[k]-top[0]);
            if(lane<8) { ids[r*8+lane]=who[lane]; prob[r*8+lane]=exp(top[lane]-top[0])/all; }""")
    n = len(scores)
    return _best(inputs=[scores], grid=(n*32, 1, 1), threadgroup=(32, 1, 1),
                 output_shapes=[(n, 8)]*2, output_dtypes=[mx.uint32, mx.float32])


def _rows(kind, width, w, rows, name):
    """The products of row `row` of w with every input vector, each weight decoded once."""
    body = {'Q4_K': _Q4_MANY, 'Q6_K': _Q6_MANY}[kind].replace("COUNT", str(rows)).replace("WIDTH", str(width))
    return f"""
        float {name}[{rows}]={{0}};
        {{ thread float* sum={name};
        for(uint block=0; block<{width//256}; ++block) {{
            auto p={w}+(row*{width//256}+block)*{SIZES[kind]};
            {body}
        }} }}"""


@lru_cache(maxsize=None)
def _shared(kinds, rows):
    gate, up, down = kinds
    first = mx.fast.metal_kernel(name=f"orion_shared_{gate}_{up}_{rows}", input_names=["x", "g", "u", "table"],
        output_names=["y"], source=f"""
        uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        {_rows(gate, 2048, 'g', rows, 'gate')}
        {_rows(up, 2048, 'u', rows, 'up')}
        for(uint n=0; n<{rows}; ++n) {{
            half a=half(simd_sum(gate[n])), b=half(simd_sum(up[n]));
            if(lane==0) y[n*512+row]=table[as_type<ushort>(a)]*b;
        }}""")
    last = mx.fast.metal_kernel(name=f"orion_shared_{down}_{rows}", input_names=["x", "d"], output_names=["y"], source=f"""
        uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
        {_rows(down, 512, 'd', rows, 'out')}
        for(uint n=0; n<{rows}; ++n) {{ half a=half(simd_sum(out[n])); if(lane==0) y[n*2048+row]=a; }}""")
    return first, last


@_grouped
def shared(x, parts, kinds, one):
    """The expert every token uses, from the bytes of the file, and its weight."""
    n, (first, last) = len(x), _shared(kinds, len(x))
    y, = first(inputs=[x, *parts[:2], _swish()], grid=(512*32, 1, 1), threadgroup=(128, 1, 1),
               output_shapes=[(n, 512)], output_dtypes=[mx.float16])
    y, = last(inputs=[y, parts[2]], grid=(2048*32, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(n, 2048)], output_dtypes=[mx.float16])
    return y, mx.sigmoid(mx.sum(x*one.astype(x.dtype), axis=1))


_warm = set()


def warm(rows, kinds):
    """Every kernel once for this number of rows: the first use takes long, and
    must not come while the GPU waits for the CPU (flow.py)."""
    if (rows, kinds) in _warm:
        return
    x = mx.zeros((rows, 2048), mx.float16)
    parts = [mx.zeros((1 << 20)//256*SIZES[k], mx.uint8) for k in kinds]
    mx.eval(shared(x, parts, kinds, mx.zeros((2048,))), best(router(x, mx.zeros((256, 2048)))),
            mix(mx.zeros((rows, 4, 2048), mx.float16), mx.zeros((8192,)),
                mx.zeros((bytes8((260, 8192)),), mx.uint8), mx.zeros((bytes8((8192, 256)),), mx.uint8)))
    _warm.add((rows, kinds))
