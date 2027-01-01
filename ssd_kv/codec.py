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
    """Fixed record. K4, V2, with the highest-error value groups kept in V8.

    `centered`: what the tokens of a page have in common, the mean of every
    channel, is taken away first and kept at 4 bits: half of the error in the
    keys, a third less in the values. Its room is that of half of the V8 groups:
    with pages of 32 tokens the record is as long as before, and other pages
    stay as they were. The idea is SealKV's (arXiv 2612.02036), no code taken.
    Chats saved without it go on without it (PageStore.attach)."""

    def __init__(self, shape, centered=True):
        _, heads, page, dim = shape
        if dim % 64:
            raise ValueError("Il formato misto richiede gruppi da 64")
        self.shape = shape
        self.groups = heads * page * dim // 64
        self.centered = centered and page == 32 and self.groups % 32 == 0
        self.promote = max(1, self.groups // (32 if self.centered else 16))
        self.means = 2*heads*dim // 64 if self.centered else 0      # groups of 64 channels
        # One FP16 scale and bias per group plus the promoted row IDs.
        self.size = (36 + 20) * self.groups + (68 + 4) * self.promote + 36 * self.means

    @staticmethod
    def _pack(x, bits):
        return mx.quantize(x, group_size=64, bits=bits)

    def _mean(self, parts, count):
        """The means of `count` pages, as something to add to every token."""
        _, heads, _, dim = self.shape
        return mx.dequantize(*parts, group_size=64, bits=4).reshape(count, 2, heads, 1, dim)

    def encode(self, page):
        means = ()
        if self.centered:
            x = mx.array(page)
            means = self._pack(mx.mean(x.astype(mx.float32), axis=2).astype(mx.float16).reshape(self.means, 64), 4)
            page = x - self._mean(means, 1)[0]
        k, v = (mx.array(x.reshape(self.groups, 64)) for x in page)
        keys = self._pack(k, 4)
        values = self._pack(v, 2)
        decoded = mx.dequantize(*values, group_size=64, bits=2)
        error = mx.sum(mx.square(v.astype(mx.float32) - decoded), axis=-1)
        idx = mx.argpartition(-error, self.promote - 1)[:self.promote]
        parts = (*keys, *values, idx, *self._pack(v[idx], 8), *means)
        mx.eval(*parts)
        return b"".join(np.asarray(x).tobytes() for x in parts)

    def decode(self, data):
        pos = 0

        def take(n, dtype):
            nonlocal pos
            result = np.frombuffer(data, dtype, n, offset=pos)
            pos += result.nbytes
            return result

        def packed(n, bits):
            return (mx.array(take(n*bits*2, np.uint32).reshape(n, -1)),
                    *(mx.array(take(n, np.float16).reshape(n, 1)) for _ in range(2)))

        def groups(n, bits):
            return mx.dequantize(*packed(n, bits), group_size=64, bits=bits)

        k = groups(self.groups, 4)
        v = groups(self.groups, 2)
        indices = take(self.promote, np.uint32)
        if int(indices.max()) >= self.groups:
            raise ValueError("Indice fuori pagina")
        v[mx.array(indices)] = groups(self.promote, 8)
        kv = mx.stack([k, v]).reshape(self.shape)
        return kv + self._mean(packed(self.means, 4), 1)[0] if self.centered else kv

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

        def packed(n, bits):
            return (mx.array(take(n*bits*2, np.uint32).reshape(count*n, -1)),
                    *(mx.array(take(n, np.float16).reshape(count*n, 1)) for _ in range(2)))

        def groups(n, bits):
            return mx.dequantize(*packed(n, bits), group_size=64, bits=bits)

        k = groups(self.groups, 4)
        v = groups(self.groups, 2)
        indices = take(self.promote, np.uint32)
        if int(indices.max()) >= self.groups:
            raise ValueError("Indice fuori pagina")
        rows = indices + np.arange(count, dtype=np.uint32)[:, None] * self.groups
        v[mx.array(rows.ravel())] = groups(self.promote, 8)
        _, heads, page, dim = self.shape
        kv = mx.stack([k, v]).reshape(2, count, heads, page, dim)
        if self.centered:
            kv = kv + self._mean(packed(self.means, 4), count).swapaxes(0, 1)
        return kv.swapaxes(1, 2).reshape(2, heads, count*page, dim)
