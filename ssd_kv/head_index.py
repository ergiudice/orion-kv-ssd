"""Session-local Qwen4 source search. Rankings are candidates, never evidence."""
from contextlib import contextmanager, ExitStack
import fcntl
from functools import partial
from tempfile import TemporaryFile
import zlib

import mlx.core as mx
import numpy as np


# Frozen on the four calibration questions in scripts/qwen_head_probe.py.
HEADS = ((11, 3), (11, 13), (7, 2), (11, 6), (11, 7), (7, 1), (7, 10), (11, 1),
         (3, 0), (7, 4), (7, 6), (11, 2), (7, 7), (7, 15), (23, 6), (7, 11))
GROUPS = {i: sorted({h//8 for j, h in HEADS if j == i}) for i in sorted({i for i, _ in HEADS})}
GROUP_IDS = [(i, g) for i in GROUPS for g in GROUPS[i]]
MAP = [GROUP_IDS.index((i, h//8)) for i, h in HEADS]
WIDTH = 144  # 256 x 4 bits + 4 FP16 scales + 4 FP16 biases
BLOCK = 2048
MAX_QUERY = 128


def pack(keys):
    parts = mx.quantize(keys.astype(mx.float16), group_size=64, bits=4)
    return np.concatenate([np.asarray(x).view('u1') for x in parts], axis=-1)


def unpack(raw):
    parts = [mx.array(raw[..., a:b].copy().view(dtype))
             for a, b, dtype in ((0, 128, 'u4'), (128, 136, 'f2'), (136, WIDTH, 'f2'))]
    return mx.dequantize(*parts, group_size=64, bits=4).astype(mx.float32)


def queries(model, tokens):
    """First token is the sink. Leave the live conversation and its KV alone."""
    if not 2 <= len(tokens) <= MAX_QUERY+1:
        raise ValueError(f"Usare da 1 a {MAX_QUERY} token per /recall")
    observed = {i: [] for i in GROUPS}
    try:
        with model.sibling(256) as session:
            for i in GROUPS:
                session.sparse[i].query_observer = observed[i].append
            session._forward(tokens, stop_after=max(GROUPS))
            by_layer = {i: mx.concatenate(parts, axis=0) for i, parts in observed.items()}
            q = mx.stack([by_layer[i][1:, h] for i, h in HEADS]).astype(mx.float32)
            mx.eval(q)
            return q
    finally:
        model._claim()


class HeadIndex:
    """One append-only stream per layer, bounded payload and turn metadata."""

    def __init__(self, max_tokens=131072, max_turns=4096):
        self.max_tokens, self.max_turns = max_tokens, max_turns
        self.ends = []
        self.error = None
        self.crc = dict.fromkeys(GROUPS, 0)
        with ExitStack() as stack:
            self.files = {i: stack.enter_context(TemporaryFile()) for i in GROUPS}
            if hasattr(fcntl, "F_NOCACHE"):
                for f in self.files.values():
                    fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
            self.stack = stack.pop_all()

    def close(self):
        self.stack.close()

    @property
    def tokens(self):
        return self.ends[-1] if self.ends else 0

    @property
    def nbytes(self):
        return self.tokens * len(GROUP_IDS) * WIDTH

    @contextmanager
    def append(self, lengths):
        """Write each layer in order. A failure rolls back the entire batch."""
        if not lengths or min(lengths) <= 0:
            raise ValueError("Turno senza token")
        end = self.tokens + sum(lengths)
        if end > self.max_tokens or len(self.ends)+len(lengths) > self.max_turns:
            raise BufferError("Indice pieno")
        counts = dict.fromkeys(GROUPS, self.tokens)
        crc = self.crc.copy()

        def write(i, keys):
            n = len(keys)
            if keys.shape != (n, 2, 256) or counts[i]+n > end:
                raise ValueError("Chiavi non allineate")
            raw = pack(keys[:, GROUPS[i], :])
            if self.files[i].write(raw) != raw.nbytes:
                raise OSError("Scrittura incompleta")
            crc[i] = zlib.crc32(raw, crc[i])
            counts[i] += n

        try:
            for f in self.files.values():
                f.seek(0, 2)
            yield write
            for i, f in self.files.items():
                if counts[i] != end or f.tell() != end*len(GROUPS[i])*WIDTH:
                    raise ValueError("Indice incompleto")
                f.flush()
        except BaseException:
            for i, f in self.files.items():
                f.truncate(self.tokens*len(GROUPS[i])*WIDTH)
            raise
        self.crc = crc
        self.ends.extend((self.tokens + np.cumsum(lengths)).tolist())

    @contextmanager
    def capture(self, model, start, end):
        """Index just the incoming user span, including on a replayed suffix."""
        def observe(i, k, offset):
            a, b = max(offset, start), min(offset + len(k), end)
            if a < b and self.error is None:
                try:
                    write(i, k[a-offset:b-offset])
                except (OSError, ValueError, RuntimeError) as exc:
                    self.error = str(exc)

        # A failed index must never cause prompt replay or swallow a model error.
        started = finished = False
        try:
            with self.append([end-start]) as write, ExitStack() as stack:
                for i in GROUPS:
                    layer = model.sparse[i]
                    stack.callback(setattr, layer, "key_observer", layer.key_observer)
                    layer.key_observer = partial(observe, i)
                started = True
                yield
                finished = True
                if self.error is not None:
                    raise OSError(self.error)
        except (BufferError, OSError, ValueError) as exc:
            if started and not finished:
                raise
            self.error = str(exc)
            if not started:
                yield

    def restore(self, cache, spans):
        """Bootstrap from verified mixed KV. Undo RoPE approximately after decode."""
        n = cache.positions[0]
        if (self.tokens or not n or any(p != n for p in cache.positions)
                or cache.store.bits != "mixed" or len(cache.positions) != 10):
            raise ValueError("Serve un indice vuoto e un prefisso completo")
        if n > self.max_tokens or len(spans) > self.max_turns:
            raise BufferError("Prefisso troppo lungo")
        mask = np.zeros(n, dtype=bool)
        last = 0
        for a, b in spans:
            if not last <= a < b <= n:
                raise ValueError("Intervalli utente non validi")
            mask[a:b] = True
            last = b

        def blocks(layer):
            cold = cache.cold_count(n)
            step = max(1, BLOCK//cache.page)
            for p in range(0, cold, step):
                pages = range(p, min(cold, p+step))
                payloads = list(cache.payloads(layer, pages, merge=True))
                yield cache.store.codec.decode_pages(payloads)[0]
            for hot in cache.hot_blocks(layer):
                yield mx.array(hot[0])

        with self.append([b-a for a, b in spans]) as write:
            for i in GROUPS:
                pos = 0
                for k in blocks(i//4):
                    ids = np.flatnonzero(mask[pos:pos+k.shape[1]])
                    if len(ids):
                        unrotated = mx.fast.rope(k.astype(mx.float32), 64, traditional=False,
                                                 base=1e7, scale=-1., offset=pos)
                        write(i, unrotated.swapaxes(0, 1)[mx.array(ids.astype('i4'))])
                    pos += k.shape[1]
                if pos != n:
                    raise ValueError("Prefisso KV incompleto")

    def _blocks(self):
        crc = dict.fromkeys(GROUPS, 0)
        for f in self.files.values():
            f.seek(0)
        for pos in range(0, self.tokens, BLOCK):
            n = min(BLOCK, self.tokens-pos)
            parts = []
            for i, f in self.files.items():
                size = n*len(GROUPS[i])*WIDTH
                raw = f.read(size)
                if len(raw) != size:
                    raise OSError("Indice troncato")
                crc[i] = zlib.crc32(raw, crc[i])
                parts.append(np.frombuffer(raw, 'u1').reshape(n, len(GROUPS[i]), WIDTH))
            yield pos, unpack(np.concatenate(parts, axis=1))
        if crc != self.crc:
            raise OSError("Checksum indice errato")

    def rank(self, q):
        """Return (one-based turn ID, attention mass), normalized over user text."""
        if q.ndim != 3 or q.shape[0] != len(HEADS) or not 1 <= q.shape[1] <= MAX_QUERY or q.shape[2] != 256:
            raise ValueError("Query non valida")
        if not self.ends:
            return []
        # Softmax over the entire stream, even for turns crossing block boundaries.
        # Keep a log mass per turn and query, never a full token attention matrix.
        masses = np.full((len(self.ends), *q.shape[:2]), -np.inf, dtype=np.float32)
        ends = np.asarray(self.ends)
        for pos, keys in self._blocks():
            first = ends.searchsorted(pos, side='right')
            last = ends.searchsorted(pos+len(keys))
            cuts = np.r_[0, ends[first:last]-pos]
            scores = (q @ keys.transpose(1, 2, 0)[MAP])/16
            peak = mx.max(scores, axis=-1, keepdims=True)
            data = np.asarray(mx.exp(scores-peak))
            sums = np.add.reduceat(data, cuts, axis=-1)
            with np.errstate(divide='ignore'):
                logs = (np.log(sums) + np.asarray(peak)).transpose(2, 0, 1)
            chunk = masses[first:last+1]
            np.logaddexp(chunk, logs, out=chunk)
        masses -= masses.max(axis=0)
        np.exp(masses, out=masses)
        masses /= masses.sum(axis=0)
        result = masses.mean(axis=(1, 2))
        if not np.isfinite(result).all():
            raise ValueError("Punteggi non finiti")
        return [(int(i)+1, float(result[i])) for i in np.argsort(-result, kind='stable')]
