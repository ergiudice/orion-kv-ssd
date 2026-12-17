"""Affine group-wise compression of cold FP16 pages only."""
import mlx.core as mx
import numpy as np


class ColdCodec:
    def __init__(self, shape, bits):
        self.group = 64
        if bits not in (4, 8) or shape[-1] % self.group:
            raise ValueError(f"KV a 4/8 bit richiede una dimensione testa multipla di {self.group}")
        # For low precision, group adjacent tokens of each key channel.
        # Values keep their normal per-token layout.
        self.channel_keys = bits == 4 and shape[-2] % self.group == 0
        self.bits = bits
        self.shape = shape
        count = int(np.prod(shape))
        self.weights = count * bits // 8
        self.scales = count // self.group * 2
        self.size = self.weights + 2 * self.scales

    def encode(self, page):
        x = mx.array(page)
        if self.channel_keys:
            x = mx.stack([x[0].swapaxes(-2, -1).reshape(x[0].shape), x[1]])
        parts = mx.quantize(x, group_size=self.group, bits=self.bits)
        mx.eval(*parts)
        return b"".join(np.asarray(x).tobytes() for x in parts)

    def decode(self, data):
        # Reconstruct lazily so all selected pages can share a GPU dispatch.
        start, end = self.weights, self.weights + self.scales

        def component(view, dtype):
            return mx.array(np.frombuffer(view, dtype=dtype).reshape(*self.shape[:-1], -1))

        x = mx.dequantize(component(data[:start], np.uint32),
                          component(data[start:end], np.float16),
                          component(data[end:], np.float16),
                          group_size=self.group, bits=self.bits)
        if self.channel_keys:
            _, h, p, d = self.shape
            x = mx.stack([x[0].reshape(h, d, p).swapaxes(-2, -1), x[1]])
        return x
