"""Muse-Glimmer conversations on the SSD: the files of ssd_kv.archive, holding
its KV, which lives in RAM as plain arrays instead of in a page store.

Each `.pages` file has, layer by layer, the keys and values of the positions
written since its parent. Layers with a sliding window, and the draft, need only
their last positions: what fell out of the window is not written, and what falls
out of it later is dropped when the chain is put together again. 52 KB a token
up to the window (72 with the draft), 13 beyond it.
"""
import hashlib
import json
import shutil
from importlib.metadata import version

import mlx.core as mx
import numpy as np
from safetensors.numpy import save

from . import archive
from .archive import FREE, LONGEST_CHAIN, Archive, _load, _open, _write
from .persistence import InvalidSnapshot, model_revision


class GlimmerArchive(Archive):
    def layout(self, slot):
        t, d, _ = slot.models
        opts = ["glimmer", self.revision, version("mlx"), t.layers, t.window, list(map(bool, t.sliding)),
                t.kv_heads, t.head_dim, d.layers, d.window, d.kv_heads, d.head_dim]
        return hashlib.sha256(json.dumps(opts).encode()).hexdigest()

    @staticmethod
    def _windows(t, d):
        """Positions each layer keeps, None for all; the draft's layers last."""
        return [t.window - 1 if s else None for s in t.sliding] + [d.window] * d.layers

    def _pages(self, conv, point, parent):
        start = parent["node"]["end"] if parent else 0
        layers, spans = conv.arrays(point), []
        end = point["position"]
        for k, _ in layers:
            spans.append(max(start, end - k.shape[2]))
        blocks = [(a, k.shape[2] - (end - at)) for (k, v), at in zip(layers, spans) for a in (k, v)]
        length = sum((a.shape[2] - s) * a.nbytes // a.shape[2] for a, s in blocks)
        depth = parent["node"]["depth"] + 1 if parent else 1
        meta = dict(parent=parent["node"]["name"] if parent else None, start=start, end=end,
                    spans=spans, depth=depth)
        path = _write(self.directory, None, meta, save({}),
                      (np.ascontiguousarray(a[:, :, s:]).data.cast("B") for a, s in blocks), length)
        point["node"] = dict(name=path.name, end=end, depth=depth)

    def save(self, conv):
        point = conv.anchor
        if (point is None or point["logits"] is None or point["end"] != point["position"]
                or not any(p is point for p in conv.points)):
            return 0
        earlier = conv.points[:next(i for i, p in enumerate(conv.points) if p is point) + 1]
        saved = [p for p in earlier if p.get("node")]
        if len(point["ids"]) - max((len(p["ids"]) for p in saved), default=0) < archive.MIN_NEW:
            return 0
        if model_revision(self.model_path) != self.revision:
            return 0            # the weights changed under a running server
        if shutil.disk_usage(self.directory).free < FREE:
            return 0
        before = self.size()
        parent = next((p for p in reversed(saved) if p["node"]["depth"] < LONGEST_CHAIN
                       and (self.directory / p["node"]["name"]).exists()), None)
        self._pages(conv, point, parent)
        ids, layout = [int(t) for t in point["ids"]], self.layout(conv.slot)
        name = hashlib.sha256(json.dumps([layout, ids]).encode()).hexdigest()[:40] + ".state"
        path = _write(self.directory, name, dict(layout=layout, tokens=ids, pages=point["node"]["name"]),
                      save(dict(logits=np.array(point["logits"]))))
        self._scan()[path] = (layout, tuple(ids))
        added = self.size() - before
        self.prune(keep=path)
        return added

    def open(self, slot, found):
        """The conversation, ready to go on. InvalidSnapshot changes nothing."""
        from .glimmer_chat import GlimmerConversation
        path, ids = found
        t, d, _ = slot.models
        files = []
        try:
            with _open(path) as f:
                meta, data, *_ = _load(f)
            if tuple(meta["tokens"]) != tuple(ids) or meta["layout"] != self.layout(slot):
                raise InvalidSnapshot("La chat salvata è di un'altra conversazione")
            name, chain = meta["pages"], []
            while name:
                if "/" in name or len(chain) > LONGEST_CHAIN:
                    raise InvalidSnapshot("Catena della chat non valida")
                f = _open(self.directory / name)
                files.append(f)
                link, _, offset, length = _load(f)
                chain.append((name, f, link, offset, length))
                name = link["parent"]
            top, chain = chain[0], chain[::-1]
            windows = self._windows(t, d)
            shapes = [(t.kv_heads, t.head_dim)] * t.layers + [(d.kv_heads, d.head_dim)] * d.layers
            parts, end = [[] for _ in windows], 0
            for _, f, link, offset, length in chain:
                if link["start"] != end or len(link["spans"]) != len(windows):
                    raise InvalidSnapshot("Pagine della chat non contigue")
                f.seek(offset)
                for i, (at, (heads, dim)) in enumerate(zip(link["spans"], shapes)):
                    if parts[i] and at > end:
                        parts[i] = []       # all of it had left the window
                    n = link["end"] - at
                    size = 2 * heads * n * dim * 2
                    raw = np.frombuffer(f.read(size), np.float16)
                    length -= size
                    parts[i].append(raw.reshape(2, 1, heads, n, dim))
                if length:
                    raise InvalidSnapshot("Pagine della chat incomplete")
                end = link["end"]
            if end != len(ids):
                raise InvalidSnapshot("Pagine della chat incomplete")
            layers = []
            for part, window in zip(parts, windows):
                both = np.concatenate(part, axis=3) if len(part) > 1 else part[0]
                if both.shape[3] < (end if window is None else min(end, window)):
                    raise InvalidSnapshot("Pagine della chat incomplete")
                layers.append(tuple(mx.array(a if window is None else a[:, :, -window:]) for a in both))
            state = dict(ids=tuple(ids), logits=mx.array(data["logits"]), kv=layers[:t.layers], position=end,
                         draft=layers[t.layers:], end=end,
                         node=dict(name=top[0], end=end, depth=top[2]["depth"]))
            mx.eval(state["logits"], layers)
        except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
            raise InvalidSnapshot(f"Chat salvata non utilizzabile: {exc}") from exc
        finally:
            for f in files:
                f.close()
        for name in [part[0] for part in chain] + [path.name]:
            archive.touch(self.directory / name)
        conv = GlimmerConversation(slot.models)
        conv.slot = slot
        conv.start(state)
        return conv
