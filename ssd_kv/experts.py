"""Session-local packed MoE cache. The router always has the final say."""
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import sys

import mlx.core as mx
import numpy as np
import psutil

from .qmv import qmm, qmv

MiB = 1 << 20
GiB = 1 << 30


def footprint():
    # RSS misses some unified Metal allocations. Darwin rusage_info_v4
    # contains ri_phys_footprint after the UUID and seven uint64 fields.
    if sys.platform == 'darwin':
        data = (ctypes.c_uint64*40)()
        if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4, ctypes.byref(data)) == 0:
            return data[9]
    return max(psutil.Process().memory_info().rss, mx.get_active_memory())


class ExpertCache:
    def __init__(self, weights, memory_gib, *, predictive=True, global_lru=False):
        if not 8 <= memory_gib <= 64:
            raise ValueError("Il budget Qwen4 deve essere fra 8 e 64 GiB")
        self.target = int(memory_gib*GiB)
        self.weights = weights
        self.layers = 40
        self.layout = []
        self.sizes = []
        for i in range(self.layers):
            layer = []
            for part in ('gate','up','down'):
                key = f'blk.{i}.ffn_{part}_exps'
                shape, kind, offset, length = weights.tensors[key]
                dims = (2048,512) if part=='down' else (512,2048)
                if (shape != (256,*dims) or kind.name not in ('Q4_K','Q6_K')
                        or length != 256*4096*(144 if kind.name=='Q4_K' else 210)):
                    raise ValueError(f"Formato esperti non supportato per {key}")
                layer.append((key, kind.name, offset, length//256))
            self.layout.append(layer)
            self.sizes.append(sum(v[-1] for v in layer))
        self.rows = [OrderedDict() for _ in self.layout]
        self.history = [None]*self.layers
        self.frequencies = [Counter() for _ in self.layout]
        self.capacity = [0]*self.layers
        # Only the ordering is shared across layers. The tensors stay in rows.
        self.order = OrderedDict() if global_lru else None
        self.limit = 0
        self.held = self.peak = 0
        self.stats = Counter()
        self.pending = {}
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.predictive = predictive
        self.matches = None
        self.step = 0
        self.resume_at = 0
        self.trials = self.successes = 0
        self.resize(prefill=True)

    def resize(self, prefill=False):
        # The prefill reserve includes the future dense tensors, activations,
        # packed KV shadow and the peak scratch space of a single layer.
        used = footprint()
        reserve = max(6750*MiB, used-self.held+672*MiB) if prefill else used-self.held+480*MiB
        space = max(0, self.target-reserve)
        free = psutil.virtual_memory().available
        # Reclaimable file data may fluctuate. Keep headroom for the OS.
        space = min(space, max(0, self.held + free - 1536*MiB))
        for i,size in enumerate(self.sizes):
            cap = min(256, space//self.layers//size)
            self.capacity[i] = cap
            while self.order is None and len(self.rows[i]) > cap:
                self.rows[i].popitem(last=False)
                self.held -= size
                self.stats['evictions'] += 1
        # Pool exactly the same bytes as the reference. The per-layer
        # capacities still bound the prefill shortlist, not decode residency.
        self.limit = sum(c*s for c, s in zip(self.capacity, self.sizes))
        if self.order is not None:
            self._make_room(0)

    def _make_room(self, size):
        while self.held + size > self.limit:
            (layer, expert), _ = self.order.popitem(last=False)
            del self.rows[layer][expert]
            self.held -= self.sizes[layer]
            self.stats['evictions'] += 1

    def _fits(self, layer):
        if self.order is not None:
            return self.sizes[layer] <= self.limit
        return bool(self.capacity[layer])

    def _touch(self, layer, expert):
        if self.order is None:
            self.rows[layer].move_to_end(expert)
        else:
            self.order.move_to_end((layer, expert))

    def observe(self, layer, route):
        """Learn hot experts and adjacent-layer transitions from the prompt only."""
        if layer == 0:
            # Decode steps count from the end of the latest prompt part, so
            # begin() aligns the history with the tokens that produced it.
            self.step = self.resume_at = 0
        self.history[layer] = route[-1024:].astype(np.uint8, copy=True)
        counts = np.bincount(route.ravel(), minlength=256)
        selected = np.argsort(-counts, kind='stable')[:self.capacity[layer]]
        self.frequencies[layer].update({int(i): min(4,int(counts[i])) for i in selected if counts[i]})
        return set(self.frequencies[layer])

    def insert(self, layer, expert, parts):
        bank = self.rows[layer]
        if not self._fits(layer):
            return
        if expert in bank:
            self._touch(layer, expert)
            return bank[expert]
        if self.order is not None:
            self._make_room(self.sizes[layer])
        elif len(bank) >= self.capacity[layer]:
            # Prefer frequent experts among the least recently used.
            counts = self.frequencies[layer]
            victim = min(list(bank)[:8], key=counts.__getitem__)
            del bank[victim]
            self.held -= self.sizes[layer]
            self.stats['evictions'] += 1
        bank[expert] = tuple(mx.array(np.frombuffer(x, np.uint8)) for x in parts)
        if self.order is not None:
            self.order[layer, expert] = None
        self.held += self.sizes[layer]
        self.peak = max(self.peak, self.held)
        return bank[expert]

    def _read_part(self, spec, expert):
        # Workers never touch MLX or mutate model state.
        key, _, start, stride = spec
        part = os.pread(self.weights.file.fileno(), stride, start+expert*stride)
        if len(part) != stride:
            raise OSError(f"Esperto troncato in {key}")
        return part

    def _read(self, i, expert):
        return [self._read_part(spec, expert) for spec in self.layout[i]]

    def _predict(self, layer, ids):
        if not self.predictive or layer+1 == self.layers or self.step < self.resume_at:
            return
        following = self.history[layer+1]
        if self.matches is None or following is None:
            return
        # The same token may be routed very differently in a new context.
        # Require a majority overlap in this layer before fetching the next.
        mask = np.zeros(256, dtype=bool)
        mask[list(ids)] = True
        matches = self.matches
        overlap = mask[self.history[layer][matches]].sum(axis=1)
        matches = matches[overlap >= 5]
        if not len(matches):
            return
        cohort = following[matches]
        votes = np.bincount(cohort.ravel(), minlength=256)
        for expert in np.argsort(-votes):
            if votes[expert]*4 < 3*len(cohort) or len(self.pending) >= 3:
                break
            if expert not in self.rows[layer+1]:
                key = (layer+1,int(expert))
                self.pending[key] = self.pool.submit(self._read, *key)
                self.stats['predicted'] += 1

    def prediction(self, state=None):
        """Swap the per-conversation prediction state (history and step);
        None starts afresh. Cached rows and frequencies stay shared."""
        old = (self.history, self.step, self.matches, self.resume_at)
        self.history, self.step, self.matches, self.resume_at = (
            state or ([None]*self.layers, 0, None, 0))
        return old

    def begin(self, tokens):
        # Match only already seen prefix positions. Never use future tokens.
        self.matches = None
        if self.predictive and self.history[0] is not None:
            n = len(self.history[0])
            end = len(tokens) - self.step - 1
            prev = np.asarray(tokens[end-n:end])
            matches = np.flatnonzero(prev == tokens[-1])
            for j in range(1, min(len(tokens), 8)):
                valid = matches[matches>=j]
                more = valid[prev[valid-j] == tokens[-1-j]]
                if not more.size:
                    break
                matches = more
            if matches.size:
                self.matches = matches
        self.step += 1
        self.resize()
        if self.step%8 == 0:
            for i,c in enumerate(self.frequencies):
                self.frequencies[i] = Counter({k:v//2 for k,v in c.items() if v>1})

    def active_rows(self, i, rows):
        """Packed weights for several tokens of layer i: those in memory, and an
        iterator over the missing ones, each read once. No prediction: the
        drafts already fill the wait."""
        if self.pending:
            raise RuntimeError("Prefetch fuori sequenza")
        bank, ready = self.rows[i], {}
        wanted = []
        for ids in rows:
            if len(ids)!=8 or min(ids)<0 or max(ids)>=256 or len(set(ids))!=8:
                raise ValueError("Selezione degli esperti non valida")
            self.stats['requests'] += 8
            self.frequencies[i].update(ids)
            for e in ids:
                if e in ready or e in wanted:
                    self.stats['hits'] += 1
                elif e in bank:
                    self.stats['hits'] += 1
                    self._touch(i, e)
                    ready[e] = bank[e]
                else:
                    wanted.append(e)
        return ready, self._fetch(i, wanted, ready)

    def _slot(self, i, busy, flying):
        """Three buffers for one expert of layer i, and whether it may stay.
        When the layer is full they are those of the expert that leaves: the
        file is read straight into them, with no copy and no new memory. Safe
        because an expert outside `busy` was last used by an earlier step,
        which the GPU has finished: the router's wait came after it."""
        bank, parts = self.rows[i], None
        keep = self._fits(i)
        if keep and self.order is not None:
            self._make_room(self.sizes[i]*(flying+1))
        elif keep and len(bank)+flying >= self.capacity[i]:
            # Prefer frequent experts among the least recently used.
            old = [e for e in list(bank)[:8] if e not in busy]
            if old:
                victim = min(old, key=self.frequencies[i].__getitem__)
                parts = bank.pop(victim)
                self.held -= self.sizes[i]
                self.stats['evictions'] += 1
            else:
                keep = False
        if parts is None:
            parts = tuple(mx.array(np.empty(spec[-1], np.uint8)) for spec in self.layout[i])
        return parts, keep

    def _fetch(self, i, wanted, busy):
        """Start reading the missing experts. Yields each one once it is there."""
        jobs, flying = [], 0
        for e in wanted:
            parts, keep = self._slot(i, busy, flying)
            flying += keep
            jobs.append((e, parts, keep, [
                self.pool.submit(self._read_into, spec, e, memoryview(np.asarray(part)))
                for spec, part in zip(self.layout[i], parts)]))
        def arrive():
            for e, parts, keep, reads in jobs:
                for job in reads:
                    job.result()
                self._account(i)
                if keep:
                    self.rows[i][e] = parts
                    if self.order is not None:
                        self.order[i, e] = None
                    self.held += self.sizes[i]
                    self.peak = max(self.peak, self.held)
                yield e, parts
        return arrive()

    def _read_into(self, spec, expert, view):
        # Workers never touch MLX or mutate model state.
        key, _, start, stride = spec
        if os.preadv(self.weights.file.fileno(), [view], start+expert*stride) != stride:
            raise OSError(f"Esperto troncato in {key}")

    def compute_rows(self, i, xs, choices, also=()):
        """apply(active()) for several tokens of layer i, same bits. The GPU
        works on the experts already here, and on `also`, while the missing
        ones arrive; an expert shared by several tokens is decoded once."""
        rows = [tuple(map(int, np.asarray(ids)[0])) for ids, _ in choices]
        ready, missing = self.active_rows(i, rows)
        users = {}
        for r, ids in enumerate(rows):
            for e in ids:
                users.setdefault(e, []).append(r)
        kinds = [spec[1] for spec in self.layout[i]]
        whole = mx.concatenate(xs) if len(xs) > 1 else xs[0]
        done = {}
        def run(e, parts):
            who = users[e]
            x = whole if len(who) == len(xs) else (
                xs[who[0]] if len(who) == 1 else mx.concatenate([xs[r] for r in who]))
            gate, up = (qmm(x, w, kind, 512, 2048) for w, kind in zip(parts[:2], kinds))
            y = qmm(gate*mx.sigmoid(gate)*up, parts[2], kinds[2], 2048, 512)
            for n, r in enumerate(who):
                done[r, e] = y[n:n+1] if len(who) > 1 else y
            return y
        mx.async_eval([run(e, parts) for e, parts in ready.items()], *also)
        for e, parts in missing:
            mx.async_eval(run(e, parts))
        return [mx.sum(mx.concatenate([done[r, e] for e in ids])*prob.reshape(-1, 1), axis=0, keepdims=True)
                for r, (ids, (_, prob)) in enumerate(zip(rows, choices))]

    def advance(self, count):
        """After a pass over several tokens, keep the predictor's alignment."""
        self.matches = None
        before, self.step = self.step, self.step + count
        if self.step//8 != before//8:
            for i,c in enumerate(self.frequencies):
                self.frequencies[i] = Counter({k:v//2 for k,v in c.items() if v>1})

    def active(self, i, ids):
        """Return packed weights in router order, including all cache misses."""
        ids = tuple(map(int,ids))
        if len(ids)!=8 or min(ids)<0 or max(ids)>=256 or len(set(ids))!=8:
            raise ValueError("Selezione degli esperti non valida")
        bank = self.rows[i]
        self.stats['requests'] += len(ids)
        self.frequencies[i].update(ids)
        ready = {}
        for e in ids:
            if e in bank:
                self.stats['hits'] += 1
                self._touch(i, e)
                ready[e] = bank[e]
        misses = [e for e in ids if e not in ready and (i,e) not in self.pending]
        # Gate, up and down live far apart in the file. Overlap those reads
        # even when only one expert is missing, with four workers at most.
        # The prefetched ones, still to be admitted, count as in use too.
        missing = self._fetch(i, misses, ids)
        for (layer,e),future in self.pending.items():
            if layer != i:
                raise RuntimeError("Prefetch fuori sequenza")
            complete = future.done()
            parts = future.result()
            self._account(i)
            self.trials += 1
            if e in ids:
                self.successes += 1
                self.stats['useful'] += 1
                self.stats['ready'] += int(complete)
                ready[e] = self._admit(i,e,parts)
            else:
                self.stats['wasted_bytes'] += self.sizes[i]
        self.pending.clear()
        if self.trials >= 24:
            if self.successes * 2 < self.trials:
                self.resume_at = self.step + 8
                self.stats['pauses'] += 1
            self.trials = self.successes = 0
        self._predict(i, ids)
        ready.update(missing)
        return tuple(zip(*(ready[e] for e in ids)))

    def _admit(self, i, e, parts):
        if self._fits(i):
            return self.insert(i,e,parts)
        return tuple(mx.array(np.frombuffer(p,np.uint8)) for p in parts)

    def _account(self,i):
        self.weights.bytes['experts'] += self.sizes[i]
        self.weights.calls['experts'] += 3

    def compute(self, i, x, choices):
        ids, prob = choices
        return self.apply(i, x, prob, self.active(i,np.asarray(ids)[0]))

    def apply(self, i, x, prob, weights):
        g,u,d = weights
        kg,ku,kd = [entry[1] for entry in self.layout[i]]
        gate = qmv(x,g,kg,512,2048)
        up = qmv(x,u,ku,512,2048)
        activation = gate*mx.sigmoid(gate)*up
        y = qmv(activation,d,kd,2048,512)
        return mx.sum(y*prob.reshape(-1,1), axis=0, keepdims=True)

    def metrics(self):
        return dict(self.stats, target=self.target, cached_bytes=self.held, peak_cached=self.peak,
                    global_lru=self.order is not None, capacity_bytes=self.limit)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()
        self.rows.clear()
        if self.order is not None:
            self.order.clear()
        self.history.clear()
        self.held = 0
