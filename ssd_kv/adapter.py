"""Independent session, no mutation or global monkey-patching of MLX-LM."""
import shutil
import tempfile

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import ArraysCache

from .accelerated import fused, layer_prefill
from .attention import exact
from .budget import auto_disk as auto_disk_bytes, auto_workspace, pressure_level
from .cache import PagedKV
from .model import full_layers, head_dim, logits, validate
from .pipeline import DecodePipeline


GIB = 1 << 30
# Streamed experts keep at least this cache when KV pages compete for RAM.
EXPERT_FLOOR = 1 << 30
# MLX's pool of freed buffers left after a prefill, beyond which it is returned.
POOL_LIMIT = 256 << 20


class Session:
    def __init__(self, model, context_limit=None, workspace_bytes=0,
                 reuse_bytes=0, lookahead=False, scratch_bytes=0, spill_hidden=False,
                 predictive=None, **options):
        """workspace_bytes="auto" takes it from free RAM, disk_bytes="auto"
        sizes the KV file to the context (see budget.auto_workspace).
        reuse_bytes="auto" keeps file pages resident in RAM as far as free
        memory allows, checked at every decode step (DecodePipeline.resize)."""
        validate(model)
        self.auto_workspace = workspace_bytes == "auto"
        auto_reuse = reuse_bytes == "auto"
        auto_disk = options.get("disk_bytes") == "auto"
        if auto_disk:
            options["disk_bytes"] = 1 << 62
        if not self.auto_workspace:
            if workspace_bytes < 0:
                raise ValueError("Spazio temporaneo negativo")
            if not auto_reuse and not 0 <= reuse_bytes <= workspace_bytes // 2:
                raise ValueError("Il riuso non può superare metà dello spazio temporaneo")
        if lookahead:
            options["prefetch"] = True
        if scratch_bytes < 0:
            raise ValueError("Budget temporanei negativo")
        self.spill_hidden = spill_hidden
        # Predict selective reads one layer ahead. Default: on with lookahead
        # and a selective fraction. Never changes which pages attention uses.
        self.predictive = (lookahead and options.get("fraction", 1.0) != 1
                           if predictive is None else predictive)
        self.directory = options.get("directory")
        self.hidden_reads = self.hidden_writes = 0
        self.scratch = scratch_bytes
        self.tile = 1024
        self.workspace = workspace_bytes
        self.layer_first_tokens = 0
        self.fused_calls = self.stream_calls = 0
        self.model = model
        layers = full_layers(model)
        self.recurrent = {i: ArraysCache(size=2) for i, layer in enumerate(model.layers)
                          if getattr(layer, "is_linear", False)}
        a = layers[0].self_attn
        context = model.args.max_position_embeddings
        if context_limit is not None:
            if not 0 < context_limit <= context:
                raise ValueError("Limite di contesto fuori finestra")
            context = context_limit
        self.cache = PagedKV(len(layers), model.args.num_key_value_heads, head_dim(model),
                             context=context, **options)
        store = self.cache.store
        hidden_bytes = 2 * model.args.hidden_size
        if auto_disk:
            try:
                free = shutil.disk_usage(self.directory or tempfile.gettempdir()).free
                store.limit = auto_disk_bytes(context, self.cache.page, store.layers,
                                              store.record_bytes, hidden_bytes, free=free,
                                              elastic=context_limit is None)
            except BaseException:
                self.cache.close()
                raise
        if self.auto_workspace:
            import psutil
            # RAM the streamed-expert cache may still claim is not free for the workspace.
            experts = getattr(model, "expert_store", None)
            pending = experts.budget - experts.cached if experts is not None else 0
            workspace_bytes, spill = auto_workspace(
                context, store.page_bytes // self.cache.page, hidden_bytes,
                reuse=0 if auto_reuse else reuse_bytes,
                available=max(0, psutil.virtual_memory().available - pending), lookahead=lookahead)
            self.workspace = workspace_bytes
            self.spill_hidden = spill_hidden or spill
            if not auto_reuse and reuse_bytes > workspace_bytes // 2:
                reuse_bytes = workspace_bytes // 2
        if auto_reuse:
            import psutil
            # Kept free for the system and other programs, as auto_workspace does.
            self.margin = max(3 << 29, psutil.virtual_memory().total // 8)
        # A quarter of the free workspace holds the next layer's prefetched pages.
        inside = 0 if auto_reuse else reuse_bytes
        ahead = (workspace_bytes - inside) // 4 if lookahead else 0
        self.pipeline = (DecodePipeline(self.cache, reuse_bytes, lookahead, ahead)
                         if reuse_bytes or lookahead else None)
        self.closed = False

    def pipeline_stats(self):
        return self.pipeline.stats() if self.pipeline else {}

    @property
    def layer_first(self):
        return self.layer_first_tokens > 0

    def prefill_plan(self, last):
        """(layer-first tokens, hidden spill, tile) for a prefill of `last`
        tokens from the current position. The plan, not the budgets, decides
        the arithmetic, so persistent prefixes key on it."""
        p = self.cache.page
        # Persistent hidden tiles plus one full FP16 KV layer. Kernel and MLP
        # temporaries for one tile are outside this explicit workspace.
        width = self.cache.store.page_bytes // p + 2 * self.model.args.hidden_size
        limit = self.workspace // width
        initial = last if last <= limit else limit // p * p
        if self.cache.positions[0]:
            return 0, False, self.tile
        if self.spill_hidden and initial < last:
            # One full layer plus room for tile input, output and transfer.
            store = self.cache.store
            hidden = 2 * self.model.args.hidden_size
            room = self.workspace - last * (width - hidden)
            kv_file = self.cache.cold_count(last) * store.record_bytes * store.layers
            tile = min(self.tile, room // (3 * hidden))
            if tile >= p and kv_file + last * hidden <= store.limit:
                return last, True, tile // p * p
        return initial, False, self.tile

    def prefill(self, ids):
        """Read out the vocabulary only once, after the last prompt chunk."""
        if self.closed:
            raise RuntimeError("Sessione chiusa")
        if not ids:
            raise ValueError("Prefisso vuoto")
        last = len(ids)
        p = self.cache.page
        initial, spill, self.tile = self.prefill_plan(last)
        if initial:
            self.cache.check_step(last, initial=True)
            if min(ids) < 0 or max(ids) >= self.model.args.vocab_size:
                raise ValueError("ID token non valido")
            try:
                self.layer_first_tokens = initial
                y = layer_prefill(self, ids[:initial], readout=initial == last, spill=spill)
                if initial == last:
                    self._release_pool()
                    return y
            except BaseException:
                self.close()
                raise
        for start in range(initial, last, p):
            y = self.step(ids[start:start+p], readout=start+p >= last)
        self._release_pool()
        return y

    # Tokens to which a prompt may be cut and continued by extend().
    grid = 1024

    def can_extend(self, last):
        """Would a prompt of `last` tokens, cut on the grid and continued with
        extend(), have the bits of one prefill? For a session still empty."""
        initial, _, tile = self.prefill_plan(last)
        return self.cache.store.bits == 16 and self.cache.index is None and (
            initial, tile) == (last, self.tile)

    def extend(self, ids, *, keep=False):
        """Go on with the prefill of the tokens before, whole tiles of them."""
        start = self.cache.positions[0]
        if not start:
            return self.prefill(ids)
        if self.closed or start != self.layer_first_tokens or start % self.tile:
            raise RuntimeError("Il prefill non può continuare da qui")
        self.cache.check_step(len(ids), span=True)
        if not ids or min(ids) < 0 or max(ids) >= self.model.args.vocab_size:
            raise ValueError("ID token non valido")
        try:
            y = layer_prefill(self, ids, spill=self.spill_hidden)
            self.layer_first_tokens = start + len(ids)
            self._release_pool()
            return y
        except BaseException:
            self.close()
            raise

    def _release_pool(self):
        """After a prefill MLX's pool of freed buffers (tiles, expert stacks)
        can hold gigabytes. With automatic reuse that RAM belongs to the KV
        pages and the experts, so return it to the system."""
        if self.pipeline and self.pipeline.auto and mx.get_cache_memory() > POOL_LIMIT:
            mx.clear_cache()

    def step(self, ids, *, decode=False, readout=True, pipelined=False, native_logits=False):
        """Use pipelined for multi-token exact passes, native_logits for ULP checks."""
        if self.closed:
            raise RuntimeError("Sessione chiusa")
        n = len(ids)
        if decode and n != 1:
            raise ValueError("Decode accetta un solo token")
        self.cache.check_step(n)
        pos = self.cache.positions[0]
        if min(ids) < 0 or max(ids) >= self.model.args.vocab_size:
            raise ValueError("ID token non valido")
        try:
            if pipelined and (decode or self.cache.fraction != 1):
                raise ValueError("Pipeline multi-token solo per passaggi exact")
            pipeline = self.pipeline if decode or pipelined else None
            if pipeline:
                if pipeline.auto:
                    pipeline.resize(self.headroom() if n == 1 else self.headroom(n))
                pipeline.predict(0)
            hidden = self.model.model.embed_tokens(mx.array([ids]))
            i = 0
            # K/V of the previous full-attention layer, appended once this
            # layer's reads are done: the GPU computes it meanwhile.
            pending = None
            for number, layer in enumerate(self.model.layers):
                if number in self.recurrent:
                    hidden = layer(hidden, cache=self.recurrent[number])
                    continue
                a = layer.self_attn
                x = layer.input_layernorm(hidden)

                h = self.model.args.num_attention_heads
                kv = self.model.args.num_key_value_heads
                q = a.q_proj(x).reshape(1, n, h, -1)
                k = a.k_proj(x).reshape(1, n, kv, -1)
                v = a.v_proj(x).reshape(1, n, kv, -1).transpose(0, 2, 1, 3)[0]
                gate = None
                if self.recurrent and getattr(a, "gated", True):    # Qwen3.5
                    q, gate = mx.split(q, 2, axis=-1)
                    q, k = a.q_norm(q), a.k_norm(k)
                elif hasattr(a, "q_norm"):  # Qwen3: per-head RMSNorm, no gate
                    q, k = a.q_norm(q), a.k_norm(k)
                q = a.rope(q.transpose(0, 2, 1, 3), offset=pos)[0]
                k = a.rope(k.transpose(0, 2, 1, 3), offset=pos)[0]
                guess = (self._next_query(number, hidden, pos)
                         if pipeline and decode and self.predictive and self.cache.fraction != 1 else None)
                if guess is not None or decode and self.cache.fraction != 1:
                    # The selector and the read predictor need the query on the CPU.
                    mx.eval(q, k, v, *([guess] if guess is not None else []))
                selected = self.cache.selected(i, query=q if decode else None)
                if guess is not None and i + 1 < len(self.cache.positions):
                    # InfiniGen: residual streams change little between layers,
                    # so the next layer's query on this layer's input predicts
                    # its pages. Only reads follow the guess, never attention.
                    pipeline.hint(i + 1, self.cache.selected(i + 1, query=guess, record=False))
                hot = pos - self.cache.cold_count(pos) * self.cache.page
                tokens = hot + n + len(selected) * self.cache.page
                # Allow space for imports, decompression and concatenation.
                needed = 3 * tokens * (self.cache.store.page_bytes // self.cache.page)
                # The retained pages share the workspace with fused attention.
                # Automatic reuse lives outside the workspace and never changes this choice.
                available = self.workspace - (self.pipeline.inside + self.pipeline.lookahead_bytes
                                              if self.pipeline else 0)
                fast = needed <= available
                whole = pipeline.glued(i, k, v) if pipeline and fast else None
                pages = (() if whole else pipeline.blocks(i, selected, fast) if pipeline else
                         self.cache.blocks(i, pages=selected, lazy=fast))
                if whole:
                    out = fused(q, *whole, (), a.scale, wait=False, extra=(k, v))
                    self.fused_calls += 1
                elif fast:
                    out = fused(q, k, v, pages, a.scale, wait=False, extra=(k, v))
                    self.fused_calls += 1
                else:
                    out = exact(q, k, v, pages, a.scale, self.cache.queued)
                    self.stream_calls += 1
                if pending is not None:
                    self.cache.append(pending[0], np.asarray(pending[1]), np.asarray(pending[2]))
                pending = (i, k, v)
                i += 1
                out = out.transpose(1, 0, 2).reshape(1, n, -1)
                if gate is not None:
                    out = out * mx.sigmoid(gate.reshape(1, n, -1))
                hidden = hidden + a.o_proj(out)
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                del k, v, q, out
            if pending is not None:
                self.cache.append(pending[0], np.asarray(pending[1]), np.asarray(pending[2]))
                pending = None
            if not readout:
                if not mx.all(mx.isfinite(hidden)).item():
                    raise FloatingPointError("Stato non finito")
                return None
            y = logits(self.model, self.model.model.norm(hidden),
                       every=readout == "all", native=native_logits)
            mx.eval(y)
            if not mx.all(mx.isfinite(y)).item():
                raise FloatingPointError("Logits non finiti")
            return y
        except BaseException:
            # A partial step cannot be resumed with a different layer offset.
            self.close()
            raise

    def workspace_reserved(self, incoming=1):
        """Charge cache residency for the live sequence, not unused positions.

        Keep self.workspace as the hard ceiling for kernel choice and prefill
        planning. Round up to a page so the caches need not resize per token.
        Derive from the cursor so snapshots and rewinds work without callbacks.
        """
        if not self.auto_workspace:
            return self.workspace
        c = self.cache
        end = c.positions[0] + incoming
        tokens = min(c.context, (end + c.page - 1) // c.page * c.page)
        kv = c.store.page_bytes // c.page
        hidden = 2 * self.model.args.hidden_size
        inside = self.pipeline.inside if self.pipeline else 0
        ahead = 0
        if self.pipeline and self.pipeline.pool:
            # File records include a header and alignment padding.
            ahead = min(self.pipeline.ahead, c.cold_count(tokens)) * c.store.record_bytes
        need = max(tokens * (kv + hidden), 3 * tokens * kv + inside + ahead)
        return min(self.workspace, need)

    def headroom(self, incoming=1):
        """Free RAM left for resident KV pages after the system margin and the
        workspace. MLX's pool of freed buffers counts as free: it is reused
        before new memory. Negative under kernel memory pressure
        (budget.pressure_level).

        With streamed MoE experts the KV pages come first: each resident page
        saves a read at every step, while each cached expert saves one only
        when a token routes to it (8 of 128 experts per layer in Qwen3-MoE).
        So the expert cache gets what the KV pages of the context so far
        leave, never less than EXPERT_FLOOR, and is resized here."""
        import psutil
        experts = getattr(self.model, "expert_store", None)
        held = self.pipeline.held()
        level = pressure_level()
        if level >= 2 and mx.get_cache_memory() > POOL_LIMIT:
            # MLX keeps freed buffers for reuse, which the kernel counts as
            # used: after a prefill this pool can hold gigabytes. Return it
            # before taking anything from the KV pages or the experts.
            mx.clear_cache()
            level = pressure_level()
        free = psutil.virtual_memory().available + mx.get_cache_memory()
        reserved = self.workspace_reserved(incoming)
        if experts is None:
            room = free - self.margin - reserved
            # The kernel's pressure level sees compression and swap that
            # available memory hides: release half on a warning, all when critical.
            if level >= 4:
                return min(room, -held)
            if level >= 2:
                return min(room, -(held // 2))
            return room
        # Memory to share between KV pages and experts, both counted in.
        pool = free - self.margin - reserved + held + experts.cached
        if level >= 2:
            # Under pressure give back a quarter of what both hold (all but
            # the floor when critical), taken from the experts first.
            used = held + experts.cached
            pool = min(pool, EXPERT_FLOOR if level >= 4 else used - max(GIB, used // 4))
        want = max(held, self.cache.cold_count(self.cache.positions[0]) * self.pipeline.row)
        kv = max(0, min(want, pool - EXPERT_FLOOR))
        experts.resize(max(0, pool - kv))
        # held never exceeds the pages written so far (want), so letting
        # the slots run ahead of the context takes nothing from the experts.
        return (kv - held) if level >= 2 else pool - EXPERT_FLOOR - held

    def _next_query(self, number, hidden, pos):
        """Approximate query of the next full-attention layer, or None."""
        following = next((j for j in range(number + 1, len(self.model.layers))
                          if j not in self.recurrent), None)
        if following is None:
            return None
        b = self.model.layers[following].self_attn
        x = self.model.layers[following].input_layernorm(hidden)
        q = b.q_proj(x).reshape(1, hidden.shape[1], self.model.args.num_attention_heads, -1)
        if self.recurrent and getattr(b, "gated", True):
            q = b.q_norm(mx.split(q, 2, axis=-1)[0])
        elif hasattr(b, "q_norm"):
            q = b.q_norm(q)
        return b.rope(q.transpose(0, 2, 1, 3), offset=pos)[0]

    def close(self):
        if not self.closed:
            self.closed = True
            self.recurrent.clear()
            if self.pipeline:
                self.pipeline.close()
            self.cache.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
