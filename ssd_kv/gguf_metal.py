"""Expand only the active Q4_K / Q6_K GGUF rows on Apple GPUs."""
from functools import lru_cache
from math import prod

import mlx.core as mx

# One lane per value. Dimensions must be whole superblocks of 256.
_Q4 = """
    uint i = thread_position_in_grid.x, j = i & 255, g = j / 32;
    auto p = raw + (i / 256) * 144;
    float d = float(as_type<half>(ushort(p[0] | (p[1]<<8))));
    float m = float(as_type<half>(ushort(p[2] | (p[3]<<8))));
    auto h = p + 4 + (g & 3);
    int s = g < 4 ? (h[0] & 63) : ((h[8] & 15) | ((h[0] >> 6) << 4));
    int z = g < 4 ? (h[4] & 63) : ((h[8] >> 4) | ((h[4] >> 6) << 4));
    int v = (p[16 + (g/2)*32 + j%32] >> (4*(g%2))) & 15;
    out[i] = half((d*s)*v - m*z);
"""
_Q6 = """
    uint i = thread_position_in_grid.x, j = i & 255;
    auto p = raw + (i / 256) * 210;
    float d = float(as_type<half>(ushort(p[208] | (p[209]<<8))));
    int lo = (p[(j/128)*64 + j%64] >> (4*((j/64)%2))) & 15;
    int hi = (p[128 + (j/128)*32 + j%32] >> (2*((j/32)%4))) & 3;
    int v = lo + 16*hi - 32;
    int scale = int(as_type<char>(p[192+j/16]));
    out[i] = half((d*scale)*v);
"""


@lru_cache(maxsize=2)
def _kernel(kind):
    return mx.fast.metal_kernel(name="orion_expand_"+kind, input_names=["raw"],
                                output_names=["out"], source={"Q4_K": _Q4, "Q6_K": _Q6}[kind])


def expand(raw, kind, shape):
    block = {"Q4_K": 144, "Q6_K": 210}[kind]
    if raw.dtype != mx.uint8 or raw.size % block or raw.size // block * 256 != prod(shape):
        raise ValueError("Blocco GGUF non valido")
    n = raw.size // block * 256
    result, = _kernel(kind)(inputs=[raw], grid=(n, 1, 1), threadgroup=(256, 1, 1),
                            output_shapes=[shape], output_dtypes=[mx.float16])
    mx.eval(result)
    return result
