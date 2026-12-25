"""Conversations kept on the SSD, so a restarted Orion resumes them unread.

A tree. Each `.pages` file holds only the KV pages (and QSA index rows) written
since its parent: a turn adds its own, and chats with the same system prompt
share the trunk. Each `.state` file holds what cannot be cut out of those pages
(recurrent states, the last partial pages, logits) and the tokens it stands for.
HiState (arXiv 2610.41508) splits hybrid models the same way.

Nothing is rounded or recomputed: a resumed conversation continues with the bits
it had when it was saved. Pages are named after their content, so two chats
share a file only when every byte is equal. Files are private and not encrypted.
"""
import hashlib
import json
import os
import shutil
from importlib.metadata import version
from pathlib import Path
import stat
import struct
import tempfile

import mlx.core as mx
import numpy as np
from safetensors.numpy import load, save

from .persistence import (_BLOCK, InvalidSnapshot, apply_state, model_revision,
                          private_directory, state_tensors)

_MAGIC = b"ORIONCH1"
_SIZES = struct.Struct("<8sQQQ")    # magic, metadata, tensors, pages

LIMIT = 24 << 30
# Never the last space on the disk: the KV of open conversations grows there.
FREE = 10 << 30
# Fewer new tokens than this are not worth a write, nor a restore.
MIN_NEW = 256
# Every link is an open file while the conversation is in use.
LONGEST_CHAIN = 32


def _write(directory, name, meta, tensors, pages=(), length=0):
    """Atomic. `name` None: the digest of the content."""
    meta = json.dumps(meta).encode()
    h = hashlib.sha256()
    tmp = tempfile.NamedTemporaryFile(dir=directory, delete=False)
    try:
        with tmp:
            for buf in (_SIZES.pack(_MAGIC, len(meta), len(tensors), length), meta, tensors):
                tmp.write(buf)
                h.update(buf)
            for buf in pages:
                tmp.write(buf)
                h.update(buf)
                length -= len(buf)
            if length:
                raise OSError("KV troncata")
            tmp.write(h.digest())
            tmp.flush()
            os.fsync(tmp.fileno())
        path = directory / (name or h.hexdigest()[:40] + ".pages")
        os.replace(tmp.name, path)
        return path
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _open(path):
    f = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb")
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        f.close()
        raise InvalidSnapshot("Il file della chat deve essere privato")
    return f


def _head(f):
    raw = f.read(_SIZES.size)
    if len(raw) != _SIZES.size:
        raise InvalidSnapshot("Intestazione incompleta")
    magic, meta, tensors, pages = _SIZES.unpack(raw)
    if magic != _MAGIC or os.fstat(f.fileno()).st_size != len(raw) + meta + tensors + pages + 32:
        raise InvalidSnapshot("File della chat incompatibile")
    text = f.read(meta)
    try:
        return json.loads(text), raw + text, tensors, pages
    except ValueError:
        raise InvalidSnapshot("Metadati della chat danneggiati")


def _load(f):
    """Metadata, tensors, and where the pages are. Checks every byte."""
    meta, raw, size, pages = _head(f)
    h = hashlib.sha256(raw)
    tensors = f.read(size)
    h.update(tensors)
    left = pages
    while left:
        buf = f.read(min(_BLOCK, left))
        if not buf:
            raise InvalidSnapshot("KV incompleta")
        h.update(buf)
        left -= len(buf)
    if h.digest() != f.read(32):
        raise InvalidSnapshot("Checksum della chat non valido")
    return meta, load(tensors), len(raw) + size, pages


def touch(path):
    """Used now: prune() forgets the oldest first."""
    try:
        os.utime(path)
    except FileNotFoundError:
        pass


class Archive:
    """Used only from the thread that runs the model."""

    def __init__(self, directory, model_path, limit=LIMIT):
        self.directory = private_directory(directory)
        self.model_path, self.limit = model_path, limit
        self.revision = model_revision(model_path)
        self.states = None      # path -> (layout, tokens)

    def layout(self, s):
        """What must be equal for the saved bytes to mean the same."""
        c = s.cache
        opts = [self.revision, version("mlx"), version("mlx-lm"), c.store.layers, list(c.store.shape),
                str(c.store.bits), c.slots, s.scratch, hasattr(s, "sparse")]
        if hasattr(s, "sparse"):
            opts += [bool(s.bank), bool(c.store.mirror)]
        else:
            opts += sorted(s.recurrent)
        return hashlib.sha256(json.dumps(opts).encode()).hexdigest()

    def _scan(self):
        if self.states is None:
            self.states = {}
            for path in self.directory.glob("*.state"):
                try:
                    with _open(path) as f:
                        meta, *_ = _head(f)
                    self.states[path] = (meta["layout"], tuple(meta["tokens"]))
                except (OSError, KeyError, InvalidSnapshot):
                    continue    # another version, or removed meanwhile
        return self.states

    def find(self, session, ids):
        """The saved conversation holding the longest prefix of `ids`, as
        (path, tokens), or None."""
        ids, layout = tuple(ids), self.layout(session)
        found = [(len(tokens), path) for path, (kind, tokens) in self._scan().items()
                 if kind == layout and ids[:len(tokens)] == tokens]
        if not found:
            return None
        n, path = max(found)
        return path, ids[:n]

    # -- saving ---------------------------------------------------------------
    def _pages(self, session, point, parent):
        """The pages between `parent` and `point`, both points of one conversation."""
        store = session.cache.store
        link = parent.node if parent is not None else dict(name=None, end=0, rows=0, depth=0)
        rows = {}
        count = link["rows"]
        if point.qwen:
            for i, (bank, _) in point.index.items():
                if bank is not None:
                    rows[f"bank.{i}"] = np.ascontiguousarray(bank[link["rows"]:])
                    count = bank.shape[0]
        meta = dict(parent=link["name"], start=link["end"], end=point.end, rows=count,
                    prefix=store.prefix_pages, depth=link["depth"] + 1)
        def blocks():
            for at in range(link["end"], point.end, _BLOCK):
                yield store.raw_read(at, min(_BLOCK, point.end - at))
        path = _write(self.directory, None, meta, save(rows), blocks(), point.end - link["end"])
        point.node = dict(name=path.name, end=point.end, rows=count, depth=link["depth"] + 1)

    def _parent(self, points, at):
        for p in reversed(points[:at]):
            node = getattr(p, "node", None)
            if node and node["depth"] < LONGEST_CHAIN and (self.directory / node["name"]).exists():
                return p
        return None

    def save(self, conv):
        """Save the point the next request will most likely share. Returns the
        bytes on disk added, 0 when there is nothing new worth saving."""
        point, s = conv.anchor, conv.session
        if (s.cache is None or s.cache.index is not None or point.logits is None
                or not any(p is point for p in conv.points)):
            return 0
        at = next(i for i, p in enumerate(conv.points) if p is point)
        known = max((len(p.ids) for p in conv.points[:at + 1]
                     if getattr(p, "node", None) or p is conv.base), default=0)
        if len(point.ids) - known < MIN_NEW:
            return 0
        if model_revision(self.model_path) != self.revision:
            return 0            # the weights changed under a running server
        if shutil.disk_usage(self.directory).free < FREE + s.cache.store.written:
            return 0
        before = self.size()
        parent = self._parent(conv.points, at)
        if parent is None and conv.base.ids and not getattr(conv.base, "node", None):
            # The system prompt: a trunk for every chat that starts with it.
            self._pages(s, conv.base, None)
            parent = conv.base
        self._pages(s, point, parent)
        layout = self.layout(s)
        ids = [int(t) for t in point.ids]
        name = hashlib.sha256(json.dumps([layout, ids]).encode()).hexdigest()[:40] + ".state"
        meta = dict(layout=layout, tokens=ids, pages=point.node["name"], tile=s.tile,
                    layers=getattr(s, "layer_first_tokens", 0))
        path = _write(self.directory, name, meta, state_tensors(point, index=False))
        states = self._scan()
        # Of the earlier turns keep the last one, for an edited question. They
        # are mostly recurrent states, 62 MiB each on Qwen4, for every turn.
        older = sorted((len(tokens), p) for p, (kind, tokens) in states.items()
                       if kind == layout and len(tokens) < len(ids) and tuple(ids[:len(tokens)]) == tokens)
        for _, p in older[:-1]:
            self.drop((p, None))
        states[path] = (layout, tuple(ids))
        added = self.size() - before
        self.prune(keep=path)
        return added

    # -- resuming -------------------------------------------------------------
    def restore(self, session, found):
        """The saved point, in a fresh session. InvalidSnapshot leaves the
        session unused or closed: open another one."""
        path, ids = found
        files = []
        try:
            with _open(path) as f:
                meta, data, *_ = _load(f)
            if tuple(meta["tokens"]) != tuple(ids) or meta["layout"] != self.layout(session):
                raise InvalidSnapshot("La chat salvata è di un'altra conversazione")
            name, chain = meta["pages"], []
            while name:
                if Path(name).name != name or len(chain) > LONGEST_CHAIN:
                    raise InvalidSnapshot("Catena della chat non valida")
                f = _open(self.directory / name)
                files.append(f)
                link, rows, offset, length = _load(f)
                chain.append((name, f, link, rows, offset, length))
                name = link["parent"]
            chain.reverse()
            c, end = session.cache, 0
            c.check_step(len(ids), initial=True)
            for _, _, link, _, _, length in chain:
                if link["start"] != end or link["end"] != end + length:
                    raise InvalidSnapshot("Pagine della chat non contigue")
                end = link["end"]
            top, link = chain[-1][0], chain[-1][2]
            if end != c.cold_count(len(ids)) * c.store.layers * c.store.record_bytes:
                raise InvalidSnapshot("Pagine della chat incomplete")
            for _, f, _, _, offset, length in chain:
                c.store.attach(f, offset, length)
            for key in {k for part in chain for k in part[3]}:
                data[key] = np.concatenate([part[3][key] for part in chain if key in part[3]])
            doc = apply_state(session, list(ids), data, link["prefix"], meta["tile"], meta["layers"])
            doc.node = dict(name=top, end=end, rows=link["rows"], depth=link["depth"])
        except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
            raise InvalidSnapshot(f"Chat salvata non utilizzabile: {exc}") from exc
        finally:
            for f in files:
                f.close()       # the store keeps its own descriptors
        for name in [part[0] for part in chain] + [path.name]:
            touch(self.directory / name)
        return doc

    def open(self, session, found):
        """The conversation `found`, ready to go on (see restore)."""
        from .conversation import Conversation
        return Conversation(session, start=self.restore(session, found))

    def drop(self, found):
        found[0].unlink(missing_ok=True)
        self._scan().pop(found[0], None)

    # -- space ----------------------------------------------------------------
    def _files(self):
        out = []
        for p in self.directory.iterdir():
            if p.suffix in (".pages", ".state"):
                try:
                    st = p.lstat()
                except FileNotFoundError:
                    continue
                out.append((st.st_mtime_ns, st.st_size, p))
        return sorted(out)

    def size(self):
        return sum(size for _, size, _ in self._files())

    def prune(self, keep=None):
        """Beyond the limit, forget the conversations used least recently, then
        the pages no remaining conversation needs."""
        files = self._files()
        total = sum(size for _, size, _ in files)
        if total <= self.limit:
            return
        links, sizes, states = {}, {p.name: size for _, size, p in files}, []
        for _, _, p in files:
            try:
                with _open(p) as f:
                    meta, *_ = _head(f)
                if p.suffix == ".pages":
                    links[p.name] = meta["parent"]
                else:
                    states.append((p, meta["pages"]))
            except (OSError, KeyError, InvalidSnapshot):
                p.unlink(missing_ok=True)
                total -= sizes.pop(p.name)
        def needed(rest):
            seen = set()
            for _, name in rest:
                while name and name not in seen:
                    seen.add(name)
                    name = links.get(name)
            return seen
        while True:
            used = needed(states)
            for name in [n for n in links if n not in used and n in sizes]:
                (self.directory / name).unlink(missing_ok=True)
                total -= sizes.pop(name)
            oldest = next((s for s in states if s[0] != keep), None)
            if total <= self.limit or oldest is None:
                return
            states.remove(oldest)
            self.drop((oldest[0], None))
            total -= sizes.pop(oldest[0].name)
