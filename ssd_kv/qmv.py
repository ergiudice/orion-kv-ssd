"""Decode-only matrix-vector products over the original GGUF superblocks."""
from functools import lru_cache

import mlx.core as mx

# A SIMD group reduces one output row. Each lane unpacks 8 values in
# registers. Round weights like the FP16 prefill, accumulate in float32.
_Q4 = """
    float d = float(as_type<half>(ushort(p[0] | p[1]<<8)));
    float m = float(as_type<half>(ushort(p[2] | p[3]<<8)));
    uint j=lane/8, g=2*j, off=4*(lane%8);
    auto h = p+4+(g&3);
    int s0 = j<2 ? (h[0]&63) : ((h[8]&15)|((h[0]>>6)<<4));
    int s1 = j<2 ? (h[1]&63) : ((h[9]&15)|((h[1]>>6)<<4));
    int z0 = j<2 ? (h[4]&63) : ((h[8]>>4)|((h[4]>>6)<<4));
    int z1 = j<2 ? (h[5]&63) : ((h[9]>>4)|((h[5]>>6)<<4));
    uchar4 bits = reinterpret_cast<device const uchar4*>(p+16)[lane];
    auto vec=reinterpret_cast<device const half4*>(v+g*32+off);
    half4 lo = half4(float4(bits & uchar4(15))*(d*s0) - m*z0);
    half4 hi = half4(float4(bits >> 4)*(d*s1) - m*z1);
    sum += dot(float4(lo),float4(vec[0])) + dot(float4(hi),float4(vec[8]));
"""
_Q6 = """
    float d = float(as_type<half>(ushort(p[208] | p[209]<<8)));
    uint b=lane/16, off=2*(lane%16);
    uchar2 hi=*reinterpret_cast<device const uchar2*>(p+128+b*32+off);
    auto lo=reinterpret_cast<device const uchar2*>(p+b*64+off);
    for(uint g=0;g<4;++g) {
        uchar2 lower=(lo[(g&1)*16]>>(4*(g/2)))&uchar2(15);
        int2 val=int2(lower)+16*int2((hi>>(2*g))&uchar2(3))-32;
        uint j=b*128+g*32+off;
        int scale=int(as_type<char>(p[192+j/16]));
        auto x2=*reinterpret_cast<device const half2*>(v+j);
        sum += dot(float2(x2),float2(half2(float2(val)*(d*scale))));
    }
"""


@lru_cache(maxsize=32)
def _qmv(kind, width, height, count, shared):
    size, body = {'Q4_K': (144, _Q4), 'Q6_K': (210, _Q6)}[kind]
    names = [f'w{j}' for j in range(count)]
    choose = ''.join(f'case {j}: matrix=w{j}; break;' for j in range(1, count))
    source = f"""
    uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
    uint expert=row/{height};
    auto matrix=w0;
    switch(expert) {{ {choose} }}
    float sum=0;
    for(uint block=0; block<{width//256}; ++block) {{
        auto p=matrix+((row%{height})*{width//256}+block)*{size};
        auto v=x+{0 if shared else width}*expert+block*256;
        {body}
    }}
    float result=simd_sum(sum);
    if(lane==0) y[row]=half(result);
    """
    return mx.fast.metal_kernel(name=f"orion_mv_{kind}_{width}_{height}_{count}_{int(shared)}",
                                input_names=['x', *names], output_names=['y'], source=source)


def qmv(x, packed, kind, height, width):
    """Use one input vector for gate/up or one per routed expert for down."""
    count = len(packed)
    size = {'Q4_K': 144, 'Q6_K': 210}[kind]
    shared = x.size == width
    if (count not in (1, 8) or height < 1 or width < 256 or width % 256 or
            x.dtype != mx.float16 or (not shared and x.size != count*width) or
            any(w.dtype != mx.uint8 or w.size != height*(width//256)*size for w in packed)):
        raise ValueError("Dimensioni non valide per il prodotto GGUF")
    y, = _qmv(kind, width, height, count, shared)(
        inputs=[x, *packed], grid=(count*height*32, 1, 1),
        threadgroup=(128, 1, 1), output_shapes=[(count, height)], output_dtypes=[mx.float16])
    return y


# Several input vectors against one matrix: each weight is decoded once and
# reused for every vector. Per vector the arithmetic is the same sequence as
# in _Q4/_Q6 above (same products, same per-lane accumulation, same simd_sum),
# so row n equals qmv(x[n]) bit for bit.
_Q4_MANY = """
    float d = float(as_type<half>(ushort(p[0] | p[1]<<8)));
    float m = float(as_type<half>(ushort(p[2] | p[3]<<8)));
    uint j=lane/8, g=2*j, off=4*(lane%8);
    auto h = p+4+(g&3);
    int s0 = j<2 ? (h[0]&63) : ((h[8]&15)|((h[0]>>6)<<4));
    int s1 = j<2 ? (h[1]&63) : ((h[9]&15)|((h[1]>>6)<<4));
    int z0 = j<2 ? (h[4]&63) : ((h[8]>>4)|((h[4]>>6)<<4));
    int z1 = j<2 ? (h[5]&63) : ((h[9]>>4)|((h[5]>>6)<<4));
    uchar4 bits = reinterpret_cast<device const uchar4*>(p+16)[lane];
    half4 lo = half4(float4(bits & uchar4(15))*(d*s0) - m*z0);
    half4 hi = half4(float4(bits >> 4)*(d*s1) - m*z1);
    for(uint n=0; n<COUNT; ++n) {
        auto vec=reinterpret_cast<device const half4*>(x+n*WIDTH+block*256+g*32+off);
        sum[n] += dot(float4(lo),float4(vec[0])) + dot(float4(hi),float4(vec[8]));
    }
"""
_Q6_MANY = """
    float d = float(as_type<half>(ushort(p[208] | p[209]<<8)));
    uint b=lane/16, off=2*(lane%16);
    uchar2 hi=*reinterpret_cast<device const uchar2*>(p+128+b*32+off);
    auto lo=reinterpret_cast<device const uchar2*>(p+b*64+off);
    for(uint g=0;g<4;++g) {
        uchar2 lower=(lo[(g&1)*16]>>(4*(g/2)))&uchar2(15);
        int2 val=int2(lower)+16*int2((hi>>(2*g))&uchar2(3))-32;
        uint j=b*128+g*32+off;
        int scale=int(as_type<char>(p[192+j/16]));
        float2 w=float2(half2(float2(val)*(d*scale)));
        for(uint n=0; n<COUNT; ++n) {
            auto x2=*reinterpret_cast<device const half2*>(x+n*WIDTH+block*256+j);
            sum[n] += dot(float2(x2),w);
        }
    }
"""


@lru_cache(maxsize=64)
def _qmm(kind, width, height, count):
    size, body = {'Q4_K': (144, _Q4_MANY), 'Q6_K': (210, _Q6_MANY)}[kind]
    body = body.replace("COUNT", str(count)).replace("WIDTH", str(width))
    source = f"""
    uint row=thread_position_in_grid.x/32, lane=thread_position_in_grid.x%32;
    float sum[{count}];
    for(uint n=0; n<{count}; ++n) sum[n]=0;
    for(uint block=0; block<{width//256}; ++block) {{
        auto p=w+(row*{width//256}+block)*{size};
        {body}
    }}
    for(uint n=0; n<{count}; ++n) {{
        float result=simd_sum(sum[n]);
        if(lane==0) y[n*{height}+row]=half(result);
    }}
    """
    return mx.fast.metal_kernel(name=f"orion_mm_{kind}_{width}_{height}_{count}",
                                input_names=['x', 'w'], output_names=['y'], source=source)


def qmm(x, packed, kind, height, width):
    """Rows of x (count, width) against one packed matrix; row n is bit-identical to qmv(x[n])."""
    size = {'Q4_K': 144, 'Q6_K': 210}[kind]
    count = x.shape[0]
    if x.ndim == 2 and count > 16:
        # Past 16 sums a GPU thread runs out of registers: 32 rows at once cost
        # half as much again as twice 16 (results/glimmer-24dec/kernel2.py).
        return mx.concatenate([qmm(x[r:r+16], packed, kind, height, width) for r in range(0, count, 16)])
    if (x.ndim != 2 or x.shape[1] != width or not count or width % 256 or
            x.dtype != mx.float16 or packed.dtype != mx.uint8 or
            packed.size != height*(width//256)*size):
        raise ValueError("Dimensioni non valide per il prodotto GGUF")
    y, = _qmm(kind, width, height, count)(
        inputs=[x, packed], grid=(height*32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(count, height)], output_dtypes=[mx.float16])
    return y
