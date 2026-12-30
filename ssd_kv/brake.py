"""Closes a reasoning that would never leave room for the answer.

Qwen4 sometimes checks the same draft again and again ("Wait, one more
thing...") until the token limit, and the answer comes out empty. Two signs,
both cheap and both without the model:

- loop: most of the last WINDOW tokens were already written, in runs of GRAM.
  On 500 recorded reasonings it stops 12 of the 32 that never ended and none
  of the 468 that did (results/freno-28dec/taratura.py);
- room: only the part of the limit kept for the answer is left.

Then the engine writes the end of the reasoning itself and the model answers
from what it has. Appending a closing text is Qwen's own way for Qwen3
(qwen.readthedocs.io, "Thinking budget"); vLLM does it with
`thinking_token_budget`. A reasoning that ends in time is never touched, so
the answer stays the same token for token."""


class Brake:
    WINDOW, GRAM, SHARE = 512, 16, 0.7

    def __init__(self, limit, closing, ends, budget=None):
        """limit: tokens for the whole answer. closing: tokens to write.
        ends: tokens after which it is no longer reasoning (its end, or a tool
        call opened inside it). budget: reasoning tokens a client allows."""
        self.closing, self.ends = list(closing), frozenset(ends)
        keep = min(4096, max(limit // 4, min(limit // 2, 512)))
        self.most = limit - keep - len(self.closing)
        self.asked = budget
        self.last, self.seen, self.old = [], set(), []
        self.count = self.repeated = 0
        self.why = None         # what made it close, for the server's numbers
        self.over = False       # the reasoning ended by itself

    def add(self, token):
        """True when the reasoning has to be closed after this token."""
        if self.over or token in self.ends:
            self.over = True
            return False
        self.count += 1
        self.last = (self.last + [token])[-self.GRAM:]
        gram = tuple(self.last)
        old = len(gram) == self.GRAM and gram in self.seen
        self.seen.add(gram)
        self.old.append(old)
        self.repeated += old
        if self.count > self.WINDOW:
            self.repeated -= self.old[-self.WINDOW-1]
        if self.asked is not None and self.count >= self.asked:
            self.why = "budget"
        elif self.count >= self.most:
            self.why = "room"
        elif self.count >= self.WINDOW and self.repeated >= self.SHARE * self.WINDOW:
            self.why = "loop"
        else:
            self.why = None
        return self.why is not None
