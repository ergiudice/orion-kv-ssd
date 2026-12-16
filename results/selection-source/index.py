"""Quest-inspired page ranking for one decode token. No page is discarded."""
import math

import numpy as np


class PageIndex:
    def __init__(self, layers, capacity, heads, dim):
        self.bounds = np.empty((layers, capacity, 2, heads, dim), np.float16)
        self.count = [0] * layers

    def add(self, layer, page, keys):
        if page != self.count[layer] or not np.isfinite(keys).all():
            raise ValueError("Pagina non contigua o key non finite")
        target = self.bounds[layer, page]
        # Inputs are already FP16. The extrema are actual elements of the page.
        np.min(keys, axis=1, out=target[0])
        np.max(keys, axis=1, out=target[1])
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

    def select(self, layer, query, fraction):
        n = self.count[layer]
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
        ranking = votes.sum(axis=(1, 2))
        chosen = np.argsort(ranking, kind="stable")[-(limit-1):] + 1
        return [0, *sorted(chosen.tolist())]
