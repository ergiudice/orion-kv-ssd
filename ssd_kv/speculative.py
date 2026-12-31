"""Self-speculative greedy generation with a selective draft and full verification.

Drafts never evict a page. Only the verified prefix enters subsequent steps.
Multi-token MLX kernels can round differently from single-token decoding.
"""
import random
import time
from array import array

import mlx.core as mx

from .sight import IMAGE


def greedy(y, place):
    """The next token from its logits. `place`: how many tokens of the answer
    come before it."""
    return mx.argmax(y).item()


class Drawn:
    """Temperature above 0: every token of the answer is drawn from the logits
    of the whole model with a noise of its own, which depends on the seed and
    on its place only. Proposals are accepted when they are the token drawn:
    they change how fast the answer comes, not its distribution. Where a check
    gives the bits of single steps (Qwen4) a seed gives the same answer too."""

    def __init__(self, sampler, seed=None):
        self.sampler = sampler
        self.seed = random.getrandbits(62) if seed is None else int(seed)

    def __call__(self, y, place):
        mx.random.seed((self.seed * 1000003 + place) % (1 << 63))
        y = y.astype(mx.float32)
        return int(self.sampler((y - mx.logsumexp(y))[None]).item())


class Speculator:
    """width: maximum draft length. adaptive=True picks 0..width per cycle from
    measured acceptance and timings. Zero means a single full step."""
    pick = staticmethod(greedy)
    selective = True   # drafts skip KV pages: pointless before any page is cold

    def __init__(self, session, draft=None, width=4, adaptive=True, margin=0.02, history=64,
                 ulps=1.5):
        cache = session.cache
        if self.selective and cache.index is None:
            raise ValueError("La bozza selettiva richiede una sessione con indice (fraction != 1)")
        if not 1 <= width < cache.page:
            raise ValueError("Ampiezza della bozza non valida")
        if draft is not None and not 0 < draft <= 1:
            raise ValueError("Quota bozza fuori da (0, 1]")
        if not 0 <= margin < float("inf"):
            raise ValueError("Margine di verifica non valido")
        if not 0 <= ulps < float("inf"):
            raise ValueError("Soglia in ulp non valida")
        if history < 0:
            raise ValueError("Storia della guardia non valida")
        self.margin = margin
        # A row is a near tie when its top-2 gap is below max(margin, ulps
        # units in the last place of the top logit in the logits dtype).
        # Measured on Llama 8B and Defiant 9B (float16 logits, top ~14-30):
        # the only divergence had a 1-ulp gap (0.0156); 2- and 3-ulp gaps
        # never changed a token, but each guard cost up to ~60 exact steps.
        self.ulps = ulps
        self.history = history   # max fixed tokens rebuilt by a near-tie guard
        self.s = session
        self.draft = draft          # fraction for drafting: None = auto
        self.width = width
        self.adaptive = adaptive
        # Running estimates: acceptance per drafted token, seconds per draft
        # step, per verification pass and per plain exact step.
        self.rate, self.t_draft, self.t_verify, self.t_plain = 0.8, None, None, None
        self.probe = 0
        self.kind = 0   # where the last draft came from
        self.fed = []   # generated tokens the session holds, in order
        self.stats = dict(cycles=0, drafted=0, accepted=0, plain=0,
                          draft_s=0.0, verify_s=0.0, replay=0, guarded=0, guard_prefix_steps=0,
                          guard_s=0.0, guard_margins=[])

    def _states(self):
        return {i: list(c.cache) for i, c in self.s.recurrent.items()}

    def _restore(self, states):
        for i, state in states.items():
            self.s.recurrent[i].cache = list(state)

    def _rewind(self, position, states):
        self.s.cache.positions[:] = [position] * len(self.s.cache.positions)
        self._restore(states)

    @staticmethod
    def _ema(old, new, k=0.3):
        return new if old is None else (1 - k) * old + k * new

    def _choose(self, room):
        """Draft length with the best expected verified tokens per second."""
        if not self.adaptive or self.t_draft is None or self.t_verify is None:
            return room
        # Calibrate against a real serial pass rather than a multi-token
        # verification that may also have included a costly replay.
        if self.t_plain is None:
            return 0
        a = min(self.rate, 0.999)
        best, value = 0, 1 / max(self.t_plain, 1e-9)
        for w in range(1, room + 1):
            tokens = (1 - a ** (w + 1)) / (1 - a)
            speed = tokens / (w * self.t_draft + self.t_verify)
            if speed > value:
                best, value = w, speed
        if best == 0:
            # Re-check now and then: acceptance can recover later in the text.
            self.probe += 1
            if self.probe % 16 == 0:
                return min(2, room)
        return best

    def _exact(self, ids, **kw):
        cache = self.s.cache
        old, cache.fraction = cache.fraction, 1.0
        try:
            return self.s.step(ids, **kw)
        finally:
            cache.fraction = old

    def _plain(self, token):
        self.stats["plain"] += 1
        tick = time.perf_counter()
        choice = self.pick(self._exact([token], decode=True), len(self.fed))
        self.t_plain = self._ema(self.t_plain, time.perf_counter()-tick)
        return choice

    def _learn(self, seconds, tokens):
        """What a whole cycle took and gave."""

    def _draft(self, token, width, stops):
        cache = self.s.cache
        old, cache.fraction = cache.fraction, self.draft
        drafts = []
        try:
            for _ in range(width):
                token = mx.argmax(self.s.step([token], decode=True)).item()
                if token in stops:
                    # EOS may be wrong. Leave it for the verifier to predict.
                    break
                drafts.append(token)
        finally:
            cache.fraction = old
        return drafts

    def _close_call(self, scores):
        if not self.margin and not self.ulps or self.pick is not greedy:     # no ties to settle in a draw
            return False
        pair = mx.topk(scores, 2, axis=-1).astype(mx.float32)
        gap = mx.abs(pair[..., 0]-pair[..., 1])
        # topk need not be sorted. Pick the winner before taking magnitude.
        # Keep only the fp32 exponent to avoid log2 rounding up near powers
        # of two. Subnormals have the same spacing as the smallest normal.
        top = mx.maximum(pair[..., 0], pair[..., 1])
        scale = (top.view(mx.int32) & 0x7f800000).view(mx.float32)
        info = mx.finfo(scores.dtype)
        ulp = info.eps * mx.maximum(scale, info.smallest_normal)
        limit = mx.maximum(self.margin, self.ulps*ulp)
        close = (gap == 0) | (gap < limit)
        if mx.any(close).item():
            self.stats["guard_margins"].append(round(mx.min(mx.where(close, gap, mx.inf)).item(), 5))
            return True
        return False

    def _verify(self, pos, states, token, drafts, anchor, history):
        inputs = [token, *drafts]
        cut = getattr(getattr(self.s, "model", None), "cut", None) if self.s.recurrent else None
        if cut:
            self.s.model.watch()
        scores = self._exact(inputs, readout="all", pipelined=True, native_logits=True)
        drawn = self.pick is not greedy
        choices = [] if drawn else mx.argmax(scores, axis=-1).tolist()
        accepted = 0
        while True:
            if drawn:
                choices.append(self.pick(scores[accepted], len(self.fed)+1+accepted))
            if accepted == len(drafts) or choices[accepted] != drafts[accepted]:
                break
            accepted += 1
        # Rows beyond the first disagreement have a hypothetical prefix.
        close = self._close_call(scores[:accepted+1])
        following = choices[accepted]
        if cut:
            cut(accepted+1 if accepted < len(drafts) and not close else None)
        if accepted < len(drafts) and not close:
            if self.s.recurrent and not cut:
                # Restore both recurrent history and the matching next logits.
                self._rewind(pos, states)
                y = self._exact(inputs[:accepted+1], pipelined=True, native_logits=True)
                self.stats["replay"] += 1
                following = following if drawn else mx.argmax(y).item()
                close = self._close_call(y)
            else:
                self.s.cache.positions[:] = [pos+1+accepted]*len(self.s.cache.positions)
        if close:
            # Earlier batched steps can perturb the state entering this cycle.
            # Rebuild a bounded prefix within the same page using fixed tokens.
            # No previous output is retracted or emitted again.
            tick = time.perf_counter()
            self.stats["guarded"] += 1
            self.stats["guard_prefix_steps"] += len(history)
            self._rewind(*anchor)
            for current in history:
                self._exact([current], decode=True)
            for accepted, current in enumerate(inputs):
                following = mx.argmax(self._exact([current], decode=True)).item()
                if accepted == len(drafts) or following != drafts[accepted]:
                    break
            self.stats["guard_s"] += time.perf_counter()-tick
        return accepted, following, close

    def iter_tokens(self, logits, limit, stops=()):
        """Yield only verified tokens. Keep the final emitted token pending at limit."""
        cache, st = self.s.cache, self.stats
        token = self.pick(logits, 0)
        remaining = limit
        anchor, history = None, []
        batched = False   # a multi-token pass happened since the anchor
        while remaining > 0 and token not in stops:
            yield token
            remaining -= 1
            if remaining == 0:
                return
            pos = cache.positions[0]
            # Reserve one prediction for the verifier and stay in the partial
            # page. The next step at a page boundary must own the eviction.
            room = min(self.width, cache.page-pos % cache.page-1, remaining-1)
            width = (self._choose(room) if room and pos % cache.page
                     and (not self.selective or cache.cold_count(pos)) else 0)
            # Never rewind through an eviction or keep an unbounded replay log.
            if pos % cache.page == 0 or len(history) >= self.history or not batched:
                anchor, history, batched = None, [], False
            if not width:
                if anchor is not None:
                    history.append(token)
                self.fed.append(token)
                token = self._plain(token)
                continue
            states = self._states()
            if anchor is None:
                anchor = (pos, states)
            tick = begun = time.perf_counter()
            drafts = self._draft(token, width, stops)
            self._rewind(pos, states)
            spent = time.perf_counter()-tick
            st["draft_s"] += spent
            attempts = min(width, len(drafts)+1)
            if self.kind != 2:      # a model's draft has its own accounts
                self.t_draft = self._ema(self.t_draft, spent/attempts)
            if not drafts:
                history.append(token)
                self.fed.append(token)
                token = self._plain(token)
                continue

            tick = time.perf_counter()
            accepted, following, guarded = self._verify(pos, states, token, drafts, anchor, history)
            self.fed += [token, *drafts[:accepted]]
            batched = not guarded
            if guarded:
                anchor, history = None, []
            else:
                history.extend([token, *drafts[:accepted]])
            token = following
            # Charge verification for recurrent replay and near-tie checks too.
            spent = time.perf_counter()-tick
            st["verify_s"] += spent
            self.t_verify = self._ema(self.t_verify, spent)
            # No observations after the first rejection.
            tested = min(accepted+1, len(drafts))
            self.rate = self._ema(self.rate, accepted/tested)
            self._learn(time.perf_counter()-begun, accepted+1)
            st["cycles"] += 1
            st["drafted"] += len(drafts)
            st["accepted"] += accepted
            remaining -= accepted
            yield from drafts[:accepted]

    def generate(self, logits, limit, stops=()):
        return list(self.iter_tokens(logits, limit, stops))


class Repeats:
    """Where the last few tokens appeared before, and what followed them.
    References: prompt lookup decoding (github.com/apoorvumang/
    prompt-lookup-decoding) and llama.cpp's ngram-simple.

    Of the last LOOK places the longest match wins, and one a little further
    than the copy before is worth NEAR tokens more: after a changed line a
    file goes on where it was. Where short matches disagree on what follows,
    only what they agree on. The three rules are Strata's (github.com/
    Niko1221/Strata, MIT); a chain of places stands for its two tables."""
    LOOK, NEAR, AHEAD = 32, 16, 512

    def __init__(self, text, ngram=3):
        self.text, self.ngram = list(text), ngram
        self.prompt = len(self.text)
        self.seen, self.indexed = {}, 0     # the last place of each n-gram
        self.before = array("i", bytes(4*ngram))    # the one before, by place
        self.last = None        # where the last long match went on, and when
        self.agreed = None      # how many tokens the places looked at agree on

    def find(self, fed, token):
        """fed: every token generated after the prompt and before `token`.
        Returns (start of the continuation or None, length of the match)."""
        text = self.text
        text += fed[len(text) - self.prompt:]
        self.index()
        return self.follow([token])

    def index(self):
        n, text = self.ngram, self.text
        for i in range(self.indexed, len(text) - n):
            key = tuple(text[i:i+n])
            self.before.append(self.seen.get(key, 0))
            self.seen[key] = i + n
        self.indexed = max(self.indexed, len(text) - n)

    def follow(self, more):
        """find() after the text it knows and `more`, tokens not yet in it."""
        return self.after(self.text[-32:] + more, now=len(self.text) + len(more))

    def after(self, tail, reach=32, now=None):
        """Where the end of `tail` appears, and how much of it, up to `reach`.
        `now`: how long the conversation is, to follow a copy as it goes on."""
        n, text = self.ngram, self.text
        self.agreed = None
        at = self.seen.get(tuple(tail[-n:]), 0) if len(tail) >= n else 0
        found, start = [], None
        if now is not None and self.last and 0 < now - self.last[1] <= self.AHEAD:
            start = self.last[0]
        for _ in range(self.LOOK):
            if not at:
                break
            size = n
            while size < reach and size < at and size < len(tail) and text[at-size-1] == tail[-size-1]:
                size += 1
            near = start is not None and start <= at <= start + self.AHEAD
            found.append((size + self.NEAR*near, at, size))
            at = self.before[at]
        if not found:
            return None, 0
        _, at, size = max(found)
        if now is not None and size >= 6:
            self.last = at, now
        if size < 16:
            others = [a for _, a, s in found if s >= 6] or [a for _, a, _ in found]
            if len(others) > 1:
                k = 0
                # A near place can win over longer matches and not be in
                # `others`: its own end of the text has to be checked too.
                while (k < 32 and at+k < len(text)
                       and all(a+k < len(text) and text[a+k] == text[at+k] for a in others)):
                    k += 1
                self.agreed = k
        return at, size


class LookupSpeculator(Speculator):
    """Drafts copied from the text already in the session. No second model
    and no draft passes; the full verification above decides every token.
    Agents rewrite files and quote documents they have just read."""
    selective = False

    def __init__(self, session, text, width=15, ngram=3, **options):
        self.model = getattr(getattr(session, "model", None), "draft", None)
        if self.model:
            # With a proposal at every cycle a near tie would write up to 64
            # tokens again one by one: 6 s with four loops of Dory.
            options.setdefault("history", 16)
        super().__init__(session, width=width, **options)
        self.repeats = Repeats(text, ngram)
        # Acceptance of short and long matches differs: one estimate each. The
        # third is for the proposals of a draft model.
        self.rates, self.kind = [0.5, 0.8, 0.8], 0
        self.spent, self.given, self.pause = 0.0, 0.0, 0    # seconds and tokens of the model's drafts

    @property
    def rate(self):
        return self.rates[self.kind] if hasattr(self, "rates") else 0.8

    @rate.setter
    def rate(self, value):
        if hasattr(self, "rates"):
            self.rates[self.kind] = value

    def _choose(self, room):
        return room   # decided in _draft, once there is something to propose

    def _draft(self, token, width, stops):
        at, size = self.repeats.find(self.fed, token)
        if self.model and (at is None or size < 6):     # it does better than a short match
            return self._propose(token, width, stops)
        if at is None:
            return []
        self.kind = int(size >= 8)
        drafts = self.repeats.text[at:at+super()._choose(width)]
        return drafts[:next((i for i, t in enumerate(drafts) if t in stops), len(drafts))]


    def _propose(self, token, width, stops):
        self.kind = 2
        if self.pause:
            self.pause -= 1
            return []
        if self.t_plain is None:
            return []           # one plain step first, to know what it costs
        if self.given > 24 and self.spent > self.given*self.t_plain:
            # Does not pay here: again in a while, from a fresh estimate.
            self.spent, self.given, self.pause = 0.0, 0.0, 64
            return []
        return self.model.propose(self.s, token, width, stops, self.pick, len(self.fed)+1)

    def _learn(self, seconds, tokens):
        if self.kind == 2:
            self.spent, self.given = .95*self.spent + seconds, .95*self.given + tokens


class Pace:
    """Seconds of a pass over n tokens, as a line a + b n fitted to the recent
    passes: the machine, the context and the expert cache all move it. Until
    the passes differ in length it keeps the shape measured on the M4 at 8 GiB,
    0.53 + 0.47 n single steps (results/migliorie-24dec/calibra.py). From the
    fifth on a token costs 0.6 of the first ones: verify() then works in two
    groups (results/scrivi-26dec/pari.py)."""
    SHAPE = 0.53, 0.47
    KNEE, BEYOND = 4, 0.6

    def __init__(self, decay=0.97):
        self.decay, self.sums = decay, [0.0]*5   # 1, n, n*n, t, n*t

    def _size(self, n):
        return min(n, self.KNEE) + self.BEYOND*max(0, n - self.KNEE)

    def add(self, n, seconds):
        # A pass that waited for something else must not bend the line.
        if self.sums[0]:
            seconds = min(seconds, 3*self(n))
        n = self._size(n)
        self.sums = [self.decay*x + y for x, y in
                     zip(self.sums, (1, n, n*n, seconds, n*seconds))]

    def __call__(self, n):
        n = self._size(n)
        one, sn, snn, st, snt = self.sums
        a, b = self.SHAPE
        if not one:
            return a + b*n
        unit = st / (a*one + b*sn)     # a single step, if the shape holds
        spread = snn - sn*sn/one
        # The shape counts as much as passes with a spread of 8.
        slope = max(0.0, (snt - sn*st/one + 8*b*unit) / (spread + 8))
        mean = sn/one
        # Never cheaper than free: at length 0 a pass costs something.
        slope = min(slope, st/one/mean)
        return st/one + slope*(n - mean)


class ExactLookup:
    """Repeated text proposed to a model whose verify() gives the very bits of
    single steps (Qwen4). A rejected token leaves no trace, so there is no
    replay and no near-tie guard: the answer is the greedy one by construction.

    `pace` learns what a pass over n tokens costs.

    With a DFlash-2 draft on the session (qwen4_dflash.py) new text is proposed
    too, wherever a long repeat is not found.

    `sources`: more text to copy from, never read by the model: the files an
    agent was shown, as it writes them back (server.plain_files)."""

    # A copy that has gone right for a while goes on WIDE tokens at a time,
    # across the pages of the KV: 30 tokens a second instead of 24. 192 at a
    # time give 34, but take the process over its 8 GiB. A wrong token costs a
    # second pass, so not for less than NARROW, and only after `trust` right
    # ones in a row (results/copia-27dec/medio.txt).
    WIDE, NARROW = 96, 64
    pick = staticmethod(greedy)

    def __init__(self, session, text, width=31, ngram=3, sources=()):
        self.s, self.width = session, width
        self.repeats = Repeats(text, ngram)
        self.sources = Repeats(sources, ngram) if len(sources) > ngram else None
        if self.sources:
            self.sources.index()
        self.run, self.trust = 0, 128
        self.fed = []
        # Tokens copied right and copies cut short, for short and long matches.
        # The third is for those that go on where the draft model stops.
        self.right, self.wrong = [2.0, 8.0, 4.0], [2.0, 2.0, 1.0]
        self.previous = None
        self.own = 0                   # how many of the last proposal were the model's
        self.pace = Pace()
        self.draft = getattr(session, "draft", None)
        self.least = 6 if self.draft else ngram     # the model does better than a short match
        # single steps saved per proposal asked, how many asked, tokens to wait
        self.gain, self.asked, self.pause = 0.0, 0, 0
        self.stats = dict(cycles=0, drafted=0, accepted=0, plain=0, verify_s=0.0,
                          draft_s=0.0, model_drafted=0, model_accepted=0, wide=0)

    def _look(self, found, more):
        """The text to copy from, where and how much of it matches: the
        conversation (`found`), or the sources where they match for longer."""
        text = self.repeats.text
        if found[0] is not None and self.repeats.agreed is not None:
            text = text[:found[0]+self.repeats.agreed]
        if found[1] < self.least:
            found = None, 0
        if self.sources:
            at, size = self.sources.after((self.repeats.text[-32:] + more)[-32:])
            if size >= 8 and size > found[1]:
                return self.sources.text, at, size
        return text, *found

    def _wide(self, at, text, limit, stops):
        """The copy to try in one large pass, or nothing."""
        if self.run < self.trust or not hasattr(self.s, "copy_room"):
            return []
        drafts = text[at:at+min(self.WIDE, limit, self.s.copy_room())-1]
        drafts = drafts[:next((i for i, t in enumerate(drafts) if t in stops or t >= IMAGE), len(drafts))]
        return drafts if len(drafts) >= self.NARROW-1 else []

    def _weigh(self, saved):
        """`saved`: single steps saved by one request to the draft. Leave it
        alone for a while when it keeps costing more than it gives. Slow and
        bounded on purpose: the first passes read cold experts from the SSD,
        and a brake on raw seconds stopped drafts that paid
        (results/qwen4-dflash2-23dec/perche.log)."""
        self.asked += 1
        self.gain = Speculator._ema(self.gain, max(-1.0, saved), 0.05)
        if self.asked >= 24 and self.gain < -0.08:
            self.gain, self.asked, self.pause = 0.0, 0, 32

    def _learn(self, kind, accepted, asked):
        """The chance that a copied token is right counts the tokens, half of
        the weight on the last 40: a copy of 28 says more than one of 1
        (results/scrivi-26dec/politica2.py)."""
        keep = 0.5 ** ((accepted + 1) / 40)
        self.right[kind] = self.right[kind]*keep + accepted
        self.wrong[kind] = self.wrong[kind]*keep + (accepted < asked)

    def _rate(self, kind):
        return min(0.99, self.right[kind] / (self.right[kind] + self.wrong[kind]))

    def _width(self, room, kind):
        a, best, value = self._rate(kind), 0, 1 / self.pace(1)
        for w in range(1, room + 1):
            speed = (1 - a ** (w + 1)) / (1 - a) / self.pace(w + 1)
            if speed > value:
                best, value = w, speed
        return best

    def _agreement(self, token, drafts, sure):
        """Use only the last raw block, including its unverified tail.
        Agreement changes how much to verify, never what gets committed.
        Calibrated on six traces (results/accetta-26dec/accordo.py).
        """
        previous = self.previous
        self.previous = len(self.fed), drafts
        if previous is None:
            return sure
        start, last = previous
        delta = len(self.fed) - start
        # The old prediction started one token after its anchor.
        if (0 < delta < len(last) and last[delta - 1] == token
                and last[:delta - 1] == self.fed[start + 1:]):
            tail = last[delta:]
            return [p ** (2/3 if d == tail[i] else 2) if i < len(tail) else p
                    for i, (d, p) in enumerate(zip(drafts, sure))]
        return [p ** 1.15 for p in sure]

    def _model(self, token, room):
        """The draft model's proposal, cut where one more token stops paying.
        The selector is somewhat too sure of itself, hence the exponent
        (results/qwen4-dflash2-23dec/accept.log)."""
        if self.pause:
            self.pause -= 1
            return []
        def cut(sure, copied=0):
            best, value, chance, expected = 0, 1 / self.pace(1), 1.0, 1.0
            for w, p in enumerate([p ** 1.5 for p in sure] + [self._rate(2)]*copied, 1):
                chance *= p
                expected += chance
                speed = expected / self.pace(w + 1)
                if speed > value:
                    best, value = w, speed
            return best
        # Each proposal adds less than the one before: when the last one seen
        # does not pay, hardly any after it does, even at the lower cost from
        # the fifth token on. Stopping early never changes the answer.
        drafts, sure = self.draft.chain(token, len(self.s.tokens), room,
                                        lambda sure: cut(sure) == len(sure))
        # Where its last tokens are in the text already, what followed them
        # there goes on from the draft: at the cost of a few rows more, a call
        # of a tool or an edit gets further (results/proposte-26dec/).
        sure = self._agreement(token, drafts, sure)
        self.own = cut(sure)
        drafts, sure = drafts[:self.own], sure[:self.own]
        more = [token, *drafts]
        text, at, size = self._look(self.repeats.follow(more), more) if drafts else ([], None, 0)
        copied = text[at:at+min(8, room-self.own)] if size > self.repeats.ngram else []
        return (drafts + copied)[:cut(sure, len(copied))]

    def iter_tokens(self, logits, limit, stops=()):
        s, st = self.s, self.stats
        token = self.pick(logits, 0)
        while limit > 0 and token not in stops:
            yield token
            limit -= 1
            if limit == 0:
                return
            text, at, size = self._look(self.repeats.find(self.fed, token), [token])
            kind = int(size >= 8)
            room = 0 if at is None else min(self.width, limit - 1, s.verify_room() - 1,
                                            len(text) - at)
            # A wide pass gives back the best tokens, not the logits to draw from.
            wide = self._wide(at, text, limit, stops) if kind and self.pick is greedy else []
            width = self._width(room, kind) if room > 0 else 0
            drafts = wide or (text[at:at+width] if width else [])
            spent, asked = 0.0, False
            if self.draft and not (drafts and kind):
                open_ = min(limit, s.verify_room()) - 1
                if open_ > 0:
                    tick, asked = time.perf_counter(), not self.pause
                    drafts = self._model(token, open_) or drafts
                    spent = time.perf_counter() - tick
                    st["draft_s"] += spent
            model = asked and bool(drafts)
            # A piece of an image is not a word to propose.
            drafts = drafts[:next((i for i, t in enumerate(drafts) if t in stops or t >= IMAGE), len(drafts))]
            tick = time.perf_counter()
            if not drafts:
                y = s.forward([token])
                token, held = self.pick(y, len(self.fed)+1), [token]
                self.pace.add(1, time.perf_counter() - tick)
                st["plain"] += 1
                if asked:
                    self._weigh(-spent / self.pace(1))
                elif room > 0:
                    # Not worth it now: let the estimate recover slowly.
                    self.wrong[kind] = max(self.right[kind] / 4, self.wrong[kind] * 0.95)
                self.fed += held
                self.run = 0
                continue
            if wide:
                best = s.copy([token, *drafts])
            else:
                best = [self.pick(y, len(self.fed)+1+i) for i, y in enumerate(s.verify([token, *drafts]))]
            accepted = 0
            while accepted < len(drafts) and best[accepted] == drafts[accepted]:
                accepted += 1
            (s.keep if wide else s.commit)(accepted + 1)
            self.fed += [token, *drafts[:accepted]]
            waited, spent = spent, time.perf_counter() - tick
            if wide:
                st["wide"] += 1
                self.trust *= 1 if accepted == len(drafts) else 2
            else:
                self.pace.add(len(drafts) + 1, spent)
            self.run = self.run + accepted + 1 if accepted == len(drafts) else 0
            if asked:
                self._weigh(accepted + 1 - (self.pace(len(drafts) + 1) + waited) / self.pace(1))
            if model:
                st["model_drafted"] += len(drafts)
                st["model_accepted"] += accepted
                if accepted >= self.own < len(drafts):
                    self._learn(2, accepted - self.own, len(drafts) - self.own)
            else:
                self._learn(kind, accepted, len(drafts))
            st["cycles"] += 1
            st["drafted"] += len(drafts)
            st["accepted"] += accepted
            st["verify_s"] += spent
            token = best[accepted]
            for t in drafts[:accepted]:
                yield t
                limit -= 1
                if limit == 0:
                    return
