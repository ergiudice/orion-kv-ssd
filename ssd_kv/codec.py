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


class MixedCodec:
    """Fixed record. K4, V2, with the highest-error value groups kept in V8."""

    def __init__(self, shape):
        _, heads, page, dim = shape
        if dim % 64:
            raise ValueError("Il formato misto richiede gruppi da 64")
        self.shape = shape
        self.groups = heads * page * dim // 64
        self.promote = max(1, self.groups // 16)
        # One FP16 scale and bias per group plus the promoted row IDs.
        self.size = (36 + 20) * self.groups + (68 + 4) * self.promote

    @staticmethod
    def _pack(x, bits):
        return mx.quantize(x, group_size=64, bits=bits)

    def encode(self, page):
        k, v = (mx.array(x.reshape(self.groups, 64)) for x in page)
        keys = self._pack(k, 4)
        values = self._pack(v, 2)
        decoded = mx.dequantize(*values, group_size=64, bits=2)
        error = mx.sum(mx.square(v.astype(mx.float32) - decoded), axis=-1)
        idx = mx.argpartition(-error, self.promote - 1)[:self.promote]
        parts = (*keys, *values, idx, *self._pack(v[idx], 8))
        mx.eval(*parts)
        return b"".join(np.asarray(x).tobytes() for x in parts)

    def decode(self, data):
        pos = 0

        def take(n, dtype):
            nonlocal pos
            result = np.frombuffer(data, dtype, n, offset=pos)
            pos += result.nbytes
            return result

        def groups(n, bits):
            w = mx.array(take(n*bits*2, np.uint32).reshape(n, -1))
            s, b = [mx.array(take(n, np.float16).reshape(n, 1)) for _ in range(2)]
            return mx.dequantize(w, s, b, group_size=64, bits=bits)

        k = groups(self.groups, 4)
        v = groups(self.groups, 2)
        indices = take(self.promote, np.uint32)
        if int(indices.max()) >= self.groups:
            raise ValueError("Indice fuori pagina")
        v[mx.array(indices)] = groups(self.promote, 8)
        return mx.stack([k, v]).reshape(self.shape)

    def decode_pages(self, payloads):
        """Decode a QSA selection in one batch, in the supplied page order.

        Same affine operations as decode(). Promotion indices are local to
        each page, so check them before translating to rows in the batch.
        """
        count = len(payloads)
        data = np.frombuffer(b"".join(payloads), np.uint8).reshape(count, self.size)
        pos = 0

        def take(n, dtype):
            nonlocal pos
            start = pos
            pos += n * np.dtype(dtype).itemsize
            return data[:, start:pos].view(dtype)

        def groups(n, bits):
            w = mx.array(take(n*bits*2, np.uint32).reshape(count*n, -1))
            s, b = [mx.array(take(n, np.float16).reshape(count*n, 1)) for _ in range(2)]
            return mx.dequantize(w, s, b, group_size=64, bits=bits)

        k = groups(self.groups, 4)
        v = groups(self.groups, 2)
        indices = take(self.promote, np.uint32)
        if int(indices.max()) >= self.groups:
            raise ValueError("Indice fuori pagina")
        rows = indices + np.arange(count, dtype=np.uint32)[:, None] * self.groups
        v[mx.array(rows.ravel())] = groups(self.promote, 8)
        _, heads, page, dim = self.shape
        kv = mx.stack([k, v]).reshape(2, count, heads, page, dim)
        return kv.swapaxes(1, 2).reshape(2, heads, count*page, dim)
