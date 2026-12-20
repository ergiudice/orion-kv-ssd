"""Quest-inspired page ranking for one decode token. No page is discarded."""
import math
from collections import Counter

import numpy as np


class PageIndex:
    def __init__(self, layers, capacity, heads, dim, fine=False):
        self.fine = fine
        self.capacity = capacity
        self.bounds = np.empty((layers, min(16, capacity), 2, heads, dim), np.float16)
        self.count = [0] * layers
        self.decisions = Counter()

    def ensure(self, count):
        """Materialize only the bounds needed by written pages."""
        old = self.bounds
        if count <= old.shape[1]:
            return
        if count > self.capacity:
            raise BufferError("Indice KV pieno")
        n = min(self.capacity, max(count, 2 * old.shape[1]))
        new = np.empty((len(old), n, *old.shape[2:]), old.dtype)
        new[:, :old.shape[1]] = old
        self.bounds = new

    def add(self, layer, page, keys):
        if page != self.count[layer]:
            raise ValueError("Pagina non contigua o key non finite")
        self.ensure(page + 1)
        target = self.bounds[layer, page]
        # Inputs are already FP16. The extrema are actual elements of the page.
        # Float32 reduction is faster on Apple Silicon. During eviction the
        # read queue is empty, so this fits in the existing transfer reserve.
        expanded = keys.astype(np.float32)
        np.min(expanded, axis=1, out=target[0])
        np.max(expanded, axis=1, out=target[1])
        if not np.isfinite(target).all():
            raise ValueError("Key non finite")
        self.count[layer] += 1

    def scores(self, layer, query):
        n = self.count[layer]
        _, _, _, heads, dim = self.bounds.shape
        if query.ndim != 3 or query.shape[1:] != (1, dim) or query.shape[0] % heads:
            raise ValueError("La selezione richiede un solo token e teste GQA compatibili")
        q = query.astype(np.float32).reshape(heads, -1, dim)
        # Split by sign instead of broadcasting the entire index over query heads.
        neg, pos = np.minimum(q, 0), np.maximum(q, 0)
        scores = np.empty((n, heads, q.shape[1]), np.float32)
        for start in range(0, n, 64):
            block = self.bounds[layer, start:min(n, start+64)].astype(np.float32)
            scores[start:start+64] = (
                np.einsum("phd,hgd->phg", block[:, 0], neg)
                + np.einsum("phd,hgd->phg", block[:, 1], pos)
            )
        return scores * (dim**-0.5)

    @staticmethod
    def adaptive_limit(ordered_votes, n):
        # Exclude pinned page 0. Votes are normalized per query head, then
        # averaged. Coverage is a ranking heuristic, not attention mass.
        if n < 4:
            return n, 100
        for pct in (25, 50):
            limit = (n*pct + 99)//100
            if limit > 1 and ordered_votes[:limit-1].sum() >= .65:
                return limit, pct
        return n, 100

    def select(self, layer, query, fraction, *, record=True):
        # record=False: a read prediction, never counted in decision statistics.
        n = self.count[layer]
        if fraction is None:
            if n < 4:
                self.decisions[100] += int(record)
                return range(n)
        else:
            limit = math.ceil(n * fraction)
            if limit >= n:
                return range(n)
            if limit == 1:
                return [0]
        scores = self.scores(layer, query)[1:]
        if not np.isfinite(scores).all():
            raise FloatingPointError("Punteggi delle pagine non finiti")
        # A single read retrieves every KV head. Combine normalized votes,
        # keeping one global budget rather than multiplying it by the head count.
        votes = np.exp(scores - scores.max(axis=0))
        votes /= votes.sum(axis=0)
        ranking = votes.mean(axis=(1, 2))
        order = np.argsort(ranking, kind="stable")[::-1]
        if fraction is None:
            if self.fine:
                # Smallest prefix reaching the vote threshold, plus page zero.
                votes_needed = np.searchsorted(np.cumsum(ranking[order]), .65) + 1
                limit = min(n, max(2, int(votes_needed) + 1))
                pct = math.ceil(limit * 100 / n)
            else:
                limit, pct = self.adaptive_limit(ranking[order], n)
            self.decisions[pct] += int(record)
            if limit == n:
                return range(n)
        chosen = order[:limit-1] + 1
        return [0, *sorted(chosen.tolist())]
