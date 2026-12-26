"""Expand only the active Q4_K / Q6_K GGUF rows on Apple GPUs, or multiply by
them as they are."""
from functools import lru_cache
from math import prod

import mlx.core as mx
import numpy as np

# One thread per group of 32 values: it reads their scale once and writes four
# at a time. Dimensions must be whole superblocks of 256.
_Q4 = """
    uint t = thread_position_in_grid.x, g = t & 7;
    auto p = raw + (t / 8) * 144;
    float d = float(as_type<half>(ushort(p[0] | (p[1]<<8))));
    float m = float(as_type<half>(ushort(p[2] | (p[3]<<8))));
    auto h = p + 4 + (g & 3);
    int s = g < 4 ? (h[0] & 63) : ((h[8] & 15) | ((h[0] >> 6) << 4));
    int z = g < 4 ? (h[4] & 63) : ((h[8] >> 4) | ((h[4] >> 6) << 4));
    float scale = d*s, low = m*z;
    auto q = (const device packed_uchar4*)(p + 16 + (g/2)*32);
    auto o = (device half4*)(out + t*32);
    uchar shift = 4*(g & 1);
    for (int j = 0; j < 8; j++)
        o[j] = half4(scale*float4((uchar4(q[j]) >> shift) & 15) - low);
"""
_Q6 = """
    uint t = thread_position_in_grid.x, g = t & 7;
    auto p = raw + (t / 8) * 210;
    float d = float(as_type<half>(ushort(p[208] | (p[209]<<8))));
    auto lo = (const device packed_uchar4*)(p + (g/4)*64 + (g & 1)*32);
    auto hi = (const device packed_uchar4*)(p + 128 + (g/4)*32);
    auto o = (device half4*)(out + t*32);
    uchar low = 4*((g/2) & 1), high = 2*(g & 3);
    for (int j = 0; j < 8; j++) {
        int4 v = int4((uchar4(lo[j]) >> low) & 15) + 16*int4((uchar4(hi[j]) >> high) & 3) - 32;
        o[j] = half4((d*int(as_type<char>(p[192 + 2*g + j/4])))*float4(v));
    }
"""


@lru_cache(maxsize=2)
def _kernel(kind):
    return mx.fast.metal_kernel(name="orion_expand_"+kind, input_names=["raw"],
                                output_names=["out"], source={"Q4_K": _Q4, "Q6_K": _Q6}[kind])


def expand(raw, kind, shape):
    block = {"Q4_K": 144, "Q6_K": 210}[kind]
    if raw.dtype != mx.uint8 or raw.size % block or raw.size // block * 256 != prod(shape):
        raise ValueError("Blocco GGUF non valido")
    result = expand_rows(raw, kind, shape, shape[0])
    mx.eval(result)
    return result


def expand_rows(raw, kind, shape, count):
    """The first `count` rows of `shape`, not evaluated. A buffer of the same
    size every time is taken back from MLX's cache instead of made anew."""
    return _kernel(kind)(inputs=[raw], grid=(prod(shape[1:])*count//32, 1, 1),
                         threadgroup=(256, 1, 1), output_shapes=[shape], output_dtypes=[mx.float16])[0]


# mx.gather_mm with sorted indices (MLX 0.32.5, steel_gemm_gather.h and mma.h),
# reading GGUF rows instead of an FP16 copy of them. Every output is the same
# chain of simdgroup_multiply_accumulate over 8 x 8 blocks along K, so the bits
# are the same. A threadgroup takes up to 32 rows of one expert and 32 columns.
_DECODE = {"Q4_K": (144, """
        float d = float(as_type<half>(ushort(p[0] | (p[1]<<8))));
        float z = float(as_type<half>(ushort(p[2] | (p[3]<<8))));
        auto h = p + 4 + (g & 3);
        int s = g < 4 ? (h[0] & 63) : ((h[8] & 15) | ((h[0] >> 6) << 4));
        int l = g < 4 ? (h[4] & 63) : ((h[8] >> 4) | ((h[4] >> 6) << 4));
        float scale = d*s, low = z*l;
        auto q = (const device packed_uchar4*)(p + 16 + (g/2)*32) + 2*part;
        for (int j = 0; j < 2; j++)
            to[j] = half4(scale*float4((uchar4(q[j]) >> uchar(4*(g & 1))) & 15) - low);
"""), "Q6_K": (210, """
        float d = float(as_type<half>(ushort(p[208] | (p[209]<<8))));
        auto lo = (const device packed_uchar4*)(p + (g/4)*64 + (g & 1)*32) + 2*part;
        auto hi = (const device packed_uchar4*)(p + 128 + (g/4)*32) + 2*part;
        float scale = d*int(as_type<char>(p[192 + 2*g + part/2]));
        for (int j = 0; j < 2; j++)
            to[j] = half4(scale*float4(int4((uchar4(lo[j]) >> uchar(4*((g/2) & 1))) & 15)
                                       + 16*int4((uchar4(hi[j]) >> uchar(2*(g & 3))) & 3) - 32));
""")}
_PRODUCT = """
    uint3 group = threadgroup_position_in_grid;
    int first = tiles[3*group.y], count = tiles[3*group.y+1], expert = tiles[3*group.y+2];
    int column = group.x*32;
    ushort lane = thread_index_in_simdgroup, thread_id = simdgroup_index_in_threadgroup*32 + lane;
    ushort part = thread_id % 4, qid = lane/4;
    ushort fm = (qid & 4) + ((lane/2) % 4), fn = (qid & 2)*2 + (lane % 2)*2;
    ushort sm = (simdgroup_index_in_threadgroup/2)*16, sn = (simdgroup_index_in_threadgroup%2)*16;
    threadgroup half4 As[32*8], Bs[32*8];
    float2 sum[2][2] = {{0, 0}, {0, 0}};
    auto rows = w + (size_t(expert)*N + column + thread_id/4)*(K/256)*SIZE;
    for (int step = 0; step < K/32; step++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int row = thread_id/4, g = step & 7;
        auto from = (const device half4*)(x + size_t(first+row)*K + step*32) + 2*part;
        for (int j = 0; j < 2; j++) As[row*8 + 2*part + j] = row < count ? from[j] : half4(0);
        {
        auto p = rows + (step/8)*SIZE;
        threadgroup half4* to = Bs + row*8 + 2*part;
        DECODE
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm >= count) continue;
        auto A = (threadgroup half*)As, B = (threadgroup half*)Bs;
        for (int k = 0; k < 32; k += 8) {
            simdgroup_matrix<float, 8, 8> a, b[2], c, out;
            for (int n = 0; n < 2; n++) {
                auto at = B + (sn + 8*n + fn)*32 + k + fm;
                reinterpret_cast<thread float2&>(b[n].thread_elements()) = float2(at[0], at[32]);
            }
            for (int m = 0; m < 2; m++) {
                auto at = A + (sm + 8*m + fm)*32 + k + fn;
                reinterpret_cast<thread float2&>(a.thread_elements()) = float2(at[0], at[1]);
                for (int n = 0; n < 2; n++) {
                    reinterpret_cast<thread float2&>(c.thread_elements()) = sum[m][n];
                    simdgroup_multiply_accumulate(out, a, b[n], c);
                    sum[m][n] = reinterpret_cast<thread float2&>(out.thread_elements());
                }
            }
        }
    }
    for (int m = 0; m < 2; m++) {
        if (sm + 8*m + fm >= count) continue;
        for (int n = 0; n < 2; n++) {
            auto to = y + size_t(first + sm + 8*m + fm)*N + column + sn + 8*n + fn;
            to[0] = half(sum[m][n].x);
            to[1] = half(sum[m][n].y);
        }
    }
"""
# Rows per expert up to which reading the packed bytes beats expanding them
# first (results/file-26dec/diretto.py).
DIRECT = 128


@lru_cache(maxsize=8)
def _product(kind, n, k):
    size, decode = _DECODE[kind]
    source = f"constexpr int N = {n}, K = {k}, SIZE = {size};" + _PRODUCT.replace("DECODE", decode)
    return mx.fast.metal_kernel(name=f"orion_gather_{kind}_{n}_{k}", input_names=["x", "w", "tiles"],
                                output_names=["y"], source=source)


def _direct(x, packed, kind, n, k, local):
    """x[r] @ rows[local[r]].T for sorted `local`, on the packed bytes."""
    experts, first = np.unique(local, return_index=True)
    tiles = [(at, min(32, end-at), e) for e, start, end in
             zip(experts.tolist(), first.tolist(), [*first[1:].tolist(), len(local)])
             for at in range(start, end, 32)]
    return _product(kind, n, k)(
        inputs=[x, packed, mx.array(np.array(tiles, np.int32))], grid=(n//32*128, len(tiles), 1),
        threadgroup=(128, 1, 1), output_shapes=[(len(local), n)], output_dtypes=[mx.float16])[0]


def _expanded(x, packed, kind, shape, count, local):
    weight = expand_rows(packed, kind, shape, count).swapaxes(-1, -2)
    return mx.gather_mm(x[:, None], weight, rhs_indices=mx.array(local.astype(np.int32)),
                        sorted_indices=True)[:, 0]


@lru_cache(maxsize=1)
def direct_is_exact():
    """Whether this GPU and this MLX give _direct the bits of gather_mm."""
    rng = np.random.default_rng(0)
    for kind, block, at, scale in (("Q4_K", 144, slice(0, 4), .0008), ("Q6_K", 210, slice(208, 210), .0001)):
        raw = rng.integers(0, 256, (3*64*2, block), np.uint8)
        raw[:, at] = np.full((at.stop-at.start)//2, scale, np.float16).view(np.uint8)
        packed, x = mx.array(raw.ravel()), mx.array(rng.normal(size=(75, 512)).astype(np.float16))
        local = np.sort(rng.integers(0, 3, 75))
        a, b = _direct(x, packed, kind, 64, 512, local), _expanded(x, packed, kind, (3, 64, 512), 3, local)
        if not mx.array_equal(a, b).item():
            return False
    return True


def gather_product(x, packed, kind, shape, count, local):
    """x[r] @ weights[local[r]].T for sorted `local`: the bits of mx.gather_mm on
    the first `count` matrices of `shape`, expanded to FP16."""
    if len(local) <= DIRECT*count and direct_is_exact():
        return _direct(x, packed, kind, *shape[1:], local)
    return _expanded(x, packed, kind, shape, count, local)


@lru_cache(maxsize=16)
def _weigh(count):
    pick = "".join(f"case {j}: from = y{j}; break; " for j in range(1, count))
    return mx.fast.metal_kernel(
        name=f"orion_weigh_{count}", input_names=["place", "prob", *(f"y{j}" for j in range(count))],
        output_names=["out"], source=f"""
    #pragma METAL fp contract(off)
    uint token = thread_position_in_grid.y, column = thread_position_in_grid.x*4;
    float4 total = 0;
    for (uint j = 8*token; j < 8*token + 8; j++) {{
        auto from = y0;
        switch (place[2*j]) {{ {pick}}}
        float4 value = float4(*(const device half4*)(from + size_t(place[2*j+1])*WIDTH + column))*prob[j];
        total = total + value;
    }}
    *(device float4*)(out + size_t(token)*WIDTH + column) = total;
""")


def weigh(outputs, place, prob):
    """mx.sum(chosen * prob[:, :, None], axis=1), bit for bit, where chosen[n, j]
    is row place[n, j, 1] of outputs[place[n, j, 0]], at most 16 FP16 matrices:
    they are read where they are, not joined and put in order first
    (results/lunghi-26dec/somma.py)."""
    width = outputs[0].shape[1]
    return _weigh(len(outputs))(
        inputs=[mx.array(place.astype(np.int32)), prob, *outputs], template=[("WIDTH", width)],
        grid=(width//4, len(place), 1), threadgroup=(64, 1, 1),
        output_shapes=[(len(place), width)], output_dtypes=[mx.float32])[0]
