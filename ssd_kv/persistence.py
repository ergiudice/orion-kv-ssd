"""Private, opt-in snapshots of one complete Orion document prefix."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import struct
import tempfile

import mlx.core as mx
import numpy as np
from safetensors.numpy import load, save

from .prefix import SharedPrefix

_HEADER = struct.Struct("<8s32sQQQQQ")
_MAGIC = b"ORION001"
_BLOCK = 4 << 20


def model_revision(path):
    """Fingerprint a local, immutable model installation without rereading GB of weights.
    A tuple is a model and its variant: other weights, other conversations."""
    if isinstance(path, tuple):
        return hashlib.sha256("".join(map(model_revision, path)).encode()).hexdigest()
    path = Path(path).resolve(strict=True)
    files = [path] if path.is_file() else sorted(
        p for p in path.iterdir() if p.suffix in (".safetensors", ".json", ".jinja", ".model"))
    if not files:
        raise ValueError("File modello assenti")
    h = hashlib.sha256()
    for p in files:
        st = p.stat()
        h.update(repr((str(p), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns,
                       st.st_ctime_ns)).encode())
    return h.hexdigest()


def cache_key(s, ids, revision):
    c = s.cache
    opts = [revision, version("mlx"), version("mlx-lm"), c.store.layers, c.store.shape,
            c.store.bits, c.slots, c.index is not None, s.scratch]
    if hasattr(s, "sparse"):
        opts += ["qwen4", bool(s.bank), bool(c.store.mirror)]
    else:
        # The prefill plan fixes the arithmetic; budgets only decide whether it fits.
        opts += ["mlx", list(s.prefill_plan(len(ids))), sorted(s.recurrent)]
    if getattr(c.store.codec, "centered", False):
        # The system prompt of an agent is the trunk of all its new chats: read
        # it again once, or they would all go on in the less precise format.
        opts.append("centered")
    if hasattr(s, "sparse") and s.bank:
        opts.append("mixer 8 bits")     # the same rule for the matrices of fuse.py
    h = hashlib.sha256(json.dumps(opts).encode())
    h.update(np.asarray(ids, dtype="<i8").tobytes())
    return h.digest()


def private_directory(directory):
    root = Path(directory).expanduser()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = root.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("Serve una cartella cache privata di proprietà dell'utente (0700)")
    return root


def snapshot_path(directory, key):
    return private_directory(directory) / (key.hex()+".kv")


def state_tensors(doc, index=True):
    """Everything of a saved point but its cold pages, serialized. Without `index`, also
    without the QSA rows, which only grow, and the expert predictor."""
    s = doc.session
    c = s.cache
    # The unfilled tail of np.empty may contain unrelated process data.
    # Keep the existing snapshot layout when the in-memory tail is compact.
    hot = np.zeros((len(c.positions), doc.hot.shape[1], *c.store.shape), dtype=doc.hot.dtype)
    hot[:, :, :, :, :doc.hot.shape[-2]] = doc.hot
    page, tail = divmod(len(doc.ids), c.page)
    if tail:
        hot[:, page % c.slots, :, :, tail:, :] = 0
    data = {"hot": hot, "logits": np.asarray(doc.logits)}
    if c.index is not None:
        data["bounds"] = np.ascontiguousarray(c.index.bounds[:, :doc.cold])
    def put(name, value):
        if value is not None:
            data[name] = np.ascontiguousarray(value)
    for i, state in doc.states.items():
        for j, x in enumerate(state):
            put(f"state.{i}.{j}", x)
    if doc.qwen:
        put("ple", doc.ple)
        for i, (bank, tail) in doc.index.items():
            if index:
                put(f"bank.{i}", bank)
            put(f"tail.{i}", tail)
        for i, kv in doc.exact.items() if index else ():
            for j, x in enumerate(kv):
                put(f"exact.{i}.{j}", x)
        if s.bank and index:
            put("routes", np.stack(s.bank.history))
    return save(data)


def write_snapshot(path, key, doc):
    s = doc.session
    if doc.used or s.cache.store.written != doc.end:
        raise ValueError("Salvare prima di iniziare le domande")
    state = state_tensors(doc)
    header = _HEADER.pack(_MAGIC, key, doc.end, len(state), s.cache.store.prefix_pages,
                          s.tile, getattr(s, "layer_first_tokens", 0))
    h = hashlib.sha256()
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            def emit(buf):
                tmp.write(buf)
                h.update(buf)
            emit(header)
            emit(state)
            for pos in range(0, doc.end, _BLOCK):
                size = min(_BLOCK, doc.end-pos)
                buf = s.cache.store.raw_read(pos, size)
                if len(buf) != size:
                    raise OSError("KV troncata")
                emit(buf)
            tmp.write(h.digest())
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class InvalidSnapshot(ValueError):
    """Damaged local snapshot. Safe to rebuild before session state is applied."""


def _read_file(f, key, cache, n):
    store = cache.store
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("Il file cache deve essere privato")
    raw = f.read(_HEADER.size)
    if len(raw) != _HEADER.size:
        raise InvalidSnapshot("Intestazione incompleta")
    magic, saved, length, size, prefix, tile, layer_tokens = _HEADER.unpack(raw)
    cold = cache.cold_count(n)
    if (magic != _MAGIC or saved != key or length != cold * store.layers * store.record_bytes
            or prefix > cold or not 1 <= tile <= 1024 or layer_tokens > n
            or size > (2 << 30) or st.st_size != len(raw)+size+length+32):
        raise InvalidSnapshot("Snapshot incompatibile")
    h = hashlib.sha256(raw)
    state = f.read(size)
    h.update(state)
    remaining = length
    while remaining:
        buf = f.read(min(_BLOCK, remaining))
        if not buf:
            raise InvalidSnapshot("KV incompleta")
        h.update(buf)
        remaining -= len(buf)
    if h.digest() != f.read(32):
        raise InvalidSnapshot("Checksum snapshot non valido")
    return load(state), prefix, tile, layer_tokens, len(raw)+size, length


def _restore_mirror(store, cold):
    # Rebuild the packed GPU mirror from CRC-checked rows, never from untrusted
    # indices or a second saved copy. Avoid polluting inference read counters.
    # Past its size the mirror fetches what the attention asks for.
    if store.mirror is None or cold > store.mirror.n:
        return
    step = max(1, _BLOCK // store.record_bytes)
    prefix = min(cold, store.prefix_pages)
    for layer in range(store.layers):
        for start in range(0, prefix, step):
            count = min(step, prefix-start)
            buf = memoryview(store.raw_read(store.offset(layer, start), count*store.record_bytes))
            for j in range(count):
                row = store._verify(buf, j*store.record_bytes, layer, start+j)
                store.mirror.append(layer, start+j, row)
    # Pages written after the first prompt: every layer of a page, then the next.
    step = max(1, step // store.layers)
    for start in range(prefix, cold, step):
        count = min(step, cold-start) * store.layers
        buf = memoryview(store.raw_read(store.offset(0, start), count*store.record_bytes))
        for j in range(count):
            page, layer = start + j//store.layers, j%store.layers
            store.mirror.append(layer, page, store._verify(buf, j*store.record_bytes, layer, page))


def read_snapshot(path, key, s, ids):
    c = s.cache
    n = len(ids)
    c.check_step(n, initial=True)
    cold = c.cold_count(n)
    hot = c.hot[:, :min(c.slots, (n+c.page-1)//c.page)]
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
        data, prefix, tile, layers, offset, length = _read_file(f, key, c, n)
        if hot.shape != data["hot"].shape or hot.dtype != data["hot"].dtype:
            raise InvalidSnapshot("Layout KV non compatibile")
        c.store.attach(f, offset, length)
    return apply_state(s, ids, data, prefix, tile, layers)


def apply_state(s, ids, data, prefix, tile, layers):
    """Continue from saved tensors, once the store has the cold pages."""
    c = s.cache
    n = len(ids)
    cold = c.cold_count(n)
    hot = c.hot[:, :min(c.slots, (n+c.page-1)//c.page)]
    if hot.shape != data["hot"].shape or hot.dtype != data["hot"].dtype:
        raise InvalidSnapshot("Layout KV non compatibile")

    def tensor(name):
        return mx.array(data[name]) if name in data else None

    try:
        c.store.prefix_pages = prefix
        c.positions[:] = [n]*len(c.positions)
        hot[:] = data["hot"]
        s.tile = tile
        if c.index is not None:
            c.index.ensure(cold)
            c.index.bounds[:, :cold] = data["bounds"]
            c.index.count[:] = [cold]*len(c.positions)
        if hasattr(s, "sparse"):
            s.tokens.extend(ids)
            s.places.extend(0, ids)
            s.ple_state = tensor("ple")
            for i in range(len(c.positions)*4):
                if i in s.sparse:
                    s.sparse[i].bank = tensor(f"bank.{i}")
                    s.sparse[i].tail = tensor(f"tail.{i}")
                    if f"exact.{i}.0" in data:
                        s.sparse[i].exact = data[f"exact.{i}.0"], data[f"exact.{i}.1"]
                else:
                    s.states[i] = tuple(tensor(f"state.{i}.{j}") for j in range(2))
            if s.bank and "routes" in data:
                s.bank.history = list(data["routes"])
            _restore_mirror(c.store, cold)
        else:
            s.layer_first_tokens = layers
            for i, state in s.recurrent.items():
                state.cache = [tensor(f"state.{i}.{j}") for j in range(len(state.cache))]
        doc = SharedPrefix.__new__(SharedPrefix)
        doc._capture(s, ids, mx.array(data["logits"]))
        return doc
    except BaseException:
        s.close()
        raise


# An opening also holds the FP16 K/V of Qwen4, 20 KiB per token.
LONGEST_OPENING = 1 << 16


def _opening(session, ids, cuts, directory, revision):
    """Bring a fresh session to ids[:cuts[-1]], from disk or by reading, and
    keep that point on disk. Returns how many tokens came from disk."""
    end = cuts[-1]
    key = hashlib.sha256(b"opening" + cache_key(session, ids[:end], revision)).digest()
    path = snapshot_path(directory, key)
    try:
        read_snapshot(path, key, session, ids[:end])
        os.utime(path)
        return end
    except (FileNotFoundError, InvalidSnapshot):
        pass
    before = _opening(session, ids, cuts[:-1], directory, revision) if cuts[:-1] else 0
    start = cuts[-2] if cuts[:-1] else 0
    doc = SharedPrefix.__new__(SharedPrefix)
    doc._capture(session, ids[:end], session.extend(list(ids[start:end]), keep=True))
    write_snapshot(path, key, doc)
    prune(path.parent, keep=path)
    return before


def persistent_prefix(session, ids, directory, model_path, *, refresh=False, openings=()):
    """Return a prefix and cache outcome. Never save a question or continuation.

    openings: increasing lengths, multiples of session.grid, at which other
    prefixes may start to differ from this one. Each opening is kept on disk
    too, and a prefix that shares one reads only the rest, with the bits of a
    single prefill. Then the outcome is "shared"; doc.restored counts the
    tokens that were not computed."""
    revision = model_revision(model_path)
    key = cache_key(session, ids, revision)
    path = snapshot_path(directory, key)
    status = "refresh" if refresh else "created"
    if not refresh:
        try:
            doc = read_snapshot(path, key, session, ids)
            os.utime(path)  # most recently used, for prune()
            doc.restored = len(ids)
            return doc, "hit"
        except FileNotFoundError:
            pass
        except InvalidSnapshot:
            status = "rebuilt"
    if openings and openings[-1] <= LONGEST_OPENING and session.can_extend(len(ids)):
        restored = _opening(session, ids, openings, directory, revision)
        doc = SharedPrefix.__new__(SharedPrefix)
        doc._capture(session, ids, session.extend(list(ids[openings[-1]:])))
        doc.restored = restored
        if restored:
            status = "shared"
    else:
        doc = SharedPrefix(session, ids)
        doc.restored = 0
    if model_revision(model_path) != revision:
        raise RuntimeError("Il modello è cambiato durante il prefill")
    write_snapshot(path, key, doc)
    prune(path.parent, keep=path)
    return doc, status


# Persistence is on by default in ssd_kv.document, so the cache is bounded.
CACHE_LIMIT = 24 << 30


def prune(directory, *, keep=None, limit=None):
    """Delete least recently used .kv snapshots of this cache beyond `limit`
    bytes, never `keep`. Returns the removed paths."""
    limit = CACHE_LIMIT if limit is None else limit
    files = []
    for p in Path(directory).glob("*.kv"):
        try:
            st = p.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            files.append((st.st_mtime, st.st_size, p))
    total = sum(size for _, size, _ in files)
    removed = []
    for _, size, p in sorted(files, key=lambda f: f[0]):
        if total <= limit:
            break
        if keep is not None and p == keep:
            continue
        try:
            p.unlink()
        except FileNotFoundError:
            pass
        total -= size
        removed.append(p)
    return removed
