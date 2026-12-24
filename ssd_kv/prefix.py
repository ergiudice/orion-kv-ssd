"""One private prefix per fresh session. Cold pages stay in the original file."""
import mlx.core as mx


class SharedPrefix:
    """Own the continuation of one open Session or Qwen4 until it closes.

    Call start with the full token sequence, then generate normally on the
    session. Only use sequentially. A new start invalidates the previous branch.
    """

    def __init__(self, session, ids):
        c = session.cache
        if not len(ids) or not c or any(c.positions):
            raise ValueError("Serve un documento e una sessione nuova")
        logits = (session.forward if hasattr(session, "sparse") else session.prefill)(list(ids))
        self._capture(session, ids, logits)

    def _capture(self, session, ids, logits):
        """Freeze the current prefix, whether just computed or restored."""
        self.session = session
        self.ids = tuple(ids)
        self.qwen = hasattr(session, "sparse")
        self.logits = logits
        c = session.cache
        self.end = c.store.written
        self.cold = c.cold_count(len(ids))
        slots = min(c.slots, (len(ids)+c.page-1)//c.page)
        # A short turn can otherwise copy a whole 64 MiB page per resume
        # point on Llama 8B. A single slot only contains the live tail.
        width = (len(ids) % c.page or c.page) if slots == 1 else c.page
        self.hot = c.hot[:, :slots, :, :, :width].copy()
        if self.qwen:
            self.expert_count = len(session.expert_counts)
            self.states = session.states.copy()
            self.ple = session.ple_state
            self.index = {i: (layer.bank, layer.tail) for i, layer in session.sparse.items()}
            self.exact = {i: layer.exact for i, layer in session.sparse.items() if layer.exact}
        else:
            self.states = {i: list(state.cache) for i, state in session.recurrent.items()}
        self.used = False

    def _rewind(self):
        s = self.session
        c = s.cache
        if s.pipeline:
            if s.pipeline.pending is not None:
                raise RuntimeError("Prefetch ancora attivo")
            # Pages of the shared prefix are unchanged by the rewind: keep them.
            s.pipeline.reset_history(keep=self.cold)
        if c.store.written != self.end:
            c.store.rewind(self.end)
        c.positions[:] = [len(self.ids)] * len(c.positions)
        c.hot[:, :self.hot.shape[1], :, :, :self.hot.shape[-2]] = self.hot
        if c.index is not None:
            c.index.count[:] = [self.cold] * len(c.positions)
            c.index.decisions.clear()
        if self.qwen:
            if c.store.mirror is not None:
                mirror = c.store.mirror
                mirror.used[:] = [min(self.cold, mirror.n)] * len(c.positions)
            del s.tokens[len(self.ids):]
            del s.expert_counts[self.expert_count:]
            s.states = self.states.copy()
            s.ple_state = self.ple
            for i, layer in s.sparse.items():
                layer.bank, layer.tail = self.index[i]
                layer.pending = None
            if hasattr(s, "_claim"):
                s._claim()  # the expert cache may be shared with another conversation
            if s.bank:
                # The expert rows are immutable model weights. Retain them but
                # realign the predictor's token offsets to the original prefix.
                s.bank.step = s.bank.resume_at = 0
                s.bank.matches = None
                s.bank.trials = s.bank.successes = 0
        else:
            for i, state in self.states.items():
                s.recurrent[i].cache = list(state)

    def start(self, ids):
        s = self.session
        n = len(self.ids)
        if s.cache is None or s.cache.hot is None:
            raise RuntimeError("Sessione chiusa")
        if tuple(ids[:n]) != self.ids:
            raise ValueError("Il prefisso tokenizzato non corrisponde al documento")
        if len(ids) > s.cache.context:
            raise ValueError("Finestra del documento superata")
        if self.used:
            self._rewind()
        self.used = True
        if len(ids) == n:
            return mx.array(self.logits)
        if not self.qwen:
            return s.prefill(ids[n:])
        for token in ids[n:]:
            y = s.forward([token])
        return y
