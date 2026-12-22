"""Private, temporary SSD archive for opt-in adaptive document chat."""
from dataclasses import dataclass, field
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from .decision import relevance, terms


# Keep explicit instructions and updates even if their vocabulary changes.
_UPDATE = re.compile(r"\b(correggo|rettifica|correzione|anzi|sostituisci|aggiornamento|"
                     r"invece di|non pi[uù]|correction|actually|instead of|no longer)\b", re.I)
_STANDING = re.compile(r"\b(ricorda|ricordati|sempre|mai|d.ora in poi|preferisco|"
                       r"remember|always|never|from now on|prefer)\b", re.I)
_ALL = re.compile(r"\b(tutt[aoie]|inter[ao]|riepilog\w*|riassum\w*|cronologia|"
                  r"all|entire|everything|summari[sz]\w*|whole)\b", re.I)
_REFERENCE = re.compile(r"\b(prima|precedent\w*|quell\w*|ricord\w*|avevam\w*|"
                        r"quest\w*|earlier|previous\w*|remember|those|that)\b", re.I)

# A global request around pasted text is about the text, unless it names the chat.
_CHAT = re.compile(r"\b(chat|conversazion\w*|cronologia|storico|dett[oi] finora|"
                   r"conversation|history)\b", re.I)
_TASK = re.compile(r"\s*(per favore,?\s+|please\s+)?(scriv\w+|cre[ai]\w*|gener\w+|invent\w+|"
                   r"compon\w+|traduc\w+|parl\w+|raccont\w+|spieg\w+|"
                   r"write|create|generate|invent|compose|translate|tell|explain)\b", re.I)
_LONG = 600    # characters: beyond this a message mostly carries pasted text
_COMMON = 3    # a word found in this many turns no longer identifies one


def instruction(text):
    """The user's own words around pasted text: the opening and closing sentence."""
    text = text.strip()
    if len(text) <= _LONG:
        return text
    first = re.split(r"[:.?!]\s", text, maxsplit=1)[0][:200]
    last = re.split(r"(?<=[.?!])\s+", text)[-1][-200:]
    return first + " . " + last


@dataclass
class Selection:
    turns: list
    omitted: int
    mode: str
    stats: dict = field(default_factory=dict)


class TurnMemory:
    """Archive whole tokenized turns. The fixed document stays outside the archive.

    The first turn owns the document separator. Every later turn starts with
    the normal end-of-answer/user separator, so whole turns can be skipped.
    """
    def __init__(self, *, semantic=False):
        self.semantic = semantic
        self.directory = TemporaryDirectory(prefix="orion-chat-")
        self.path = Path(self.directory.name) / "turns.sqlite"
        self.db = sqlite3.connect(self.path)
        try:
            self.db.execute("PRAGMA cache_size=-1024")
            self.db.execute("CREATE TABLE turns(id INTEGER PRIMARY KEY, ids BLOB, pinned INT, source TEXT)")
            self.db.execute("CREATE INDEX required ON turns(pinned) WHERE pinned=1")
            self.db.execute("CREATE VIRTUAL TABLE search USING fts5(words)")
        except BaseException:
            self.close()
            raise
        self.count = self.total = 0

    def close(self):
        self.db.close()
        self.directory.cleanup()

    def add(self, question, answer, tokens):
        # pinned: 1 required, 2 only the pasted part looks like an instruction,
        # so keep it when there is room but never refuse a question for it.
        own = instruction(question)
        update = bool(_UPDATE.search(own))
        pin = int(self.count == 0 or update or bool(_STANDING.search(own)))
        if not pin and (_UPDATE.search(question) or _STANDING.search(question)):
            pin = 2
        words = " ".join(terms(question + " " + answer))
        with self.db:
            if update and self.count:
                self.db.execute("UPDATE turns SET pinned=1 WHERE id=?", (self.count,))
            source = f"Utente: {question}\nAssistente: {answer}" if self.semantic else None
            row = self.db.execute("INSERT INTO turns(ids,pinned,source) VALUES (?,?,?)",
                                  (np.asarray(tokens, dtype="<i4").tobytes(), pin, source))
            self.db.execute("INSERT INTO search(rowid,words) VALUES (?,?)", (row.lastrowid, words))
        self.count += 1
        self.total += len(tokens)

    def _rank(self, query):
        # Quote terms even if the user enters FTS operators. Limit retrieval
        # and scoring independently of the size of the conversation.
        match = " OR ".join(f'"{w}"' for w in query[:32])
        if not match:
            return []
        rows = self.db.execute("SELECT rowid,words FROM search WHERE search MATCH ? "
                               "ORDER BY rank LIMIT 32", (match,))
        scores = [(relevance(query, words.split()), i) for i, words in rows]
        return sorted(scores, reverse=True)

    def _generic(self, question, query, ranked, pasted):
        """Matches worth keeping when they fit, but no reason to refuse.

        "Scrivi una frase sulla pioggia" matches every earlier "Scrivi una
        frase…". A question, or a request without any new word, keeps all of
        its sources; numbers always identify one. Around pasted text only
        identifiers are required: the closing words may belong to the text."""
        if pasted:
            telling = {w for w in query if len(w) > 1 and any(c.isdigit() for c in w)}
            return self._without(telling, ranked)
        if not _TASK.match(question) or "?" in question:
            return set()
        seen = {w: self.db.execute("SELECT count(*) FROM search WHERE search MATCH ?",
                                   (f'"{w}"',)).fetchone()[0] for w in query}
        if all(seen.values()):
            return set()
        telling = {w for w, n in seen.items() if n < _COMMON or any(c.isdigit() for c in w)}
        return self._without(telling, ranked)

    def _without(self, telling, ranked):
        return {i for _, i in ranked if telling.isdisjoint(
            self.db.execute("SELECT words FROM search WHERE rowid=?", (i,)).fetchone()[0].split())}

    def select(self, question, room, *, active=()):
        """room excludes the document, incoming question and output allowance."""
        if room < 0:
            raise BufferError("Domanda e risposta superano il contesto disponibile")
        if not self.count:
            return self._all()
        full = self.total <= room
        # Avoid invalidating an inexpensive, reusable KV prefix on short chats.
        compressed = active and len(active) < self.count
        if full and (self.semantic or not compressed and (self.total <= 4096 or self.count <= 3)):
            return self._all()
        own = instruction(question)
        pasted = own != question.strip()
        if _ALL.search(own) and (not pasted or _CHAT.search(own)):
            if full:
                return self._all()
            raise BufferError("La richiesta globale richiede più contesto della finestra disponibile")

        query = terms(own)
        ranked = self._rank(query)
        generic = self._generic(own, query, ranked, pasted)
        # "Questo" beside pasted text points at the text.
        reference = not pasted and _REFERENCE.search(question)
        confident = bool(ranked and ranked[0][0] >= .5)
        if self.semantic:
            if not query or (reference and not confident):
                raise BufferError("Contesto pieno e riferimenti incerti. Specifica l'argomento da recuperare")
        elif not confident:
            if full and (not compressed or ranked or not pasted and len(query) < 3 or reference):
                return self._all()
            # A self-contained change of topic can continue on the recent
            # tail. Don't guess what an ambiguous reference stands for.
            if not pasted and len(query) < 3 or reference:
                raise BufferError("Contesto pieno e riferimenti incerti. Specifica l'argomento da recuperare")

        # Never split an exchange. Always keep the latest exchange and all
        # standing instructions. Refuse rather than drop a required passage.
        chosen = set()
        left = room
        for i, size in self.db.execute("SELECT id,length(ids)/4 FROM turns "
                                       "WHERE pinned=1 OR id=?", (self.count,)):
            chosen.add(i)
            left -= size
            if left < 0:
                raise BufferError("Istruzioni e turni necessari superano il contesto disponibile")

        def reserve(required):
            nonlocal left
            for i in required:
                if i in chosen:
                    continue
                size, = self.db.execute("SELECT length(ids)/4 FROM turns WHERE id=?", (i,)).fetchone()
                if size > left:
                    raise BufferError("Le fonti pertinenti superano il contesto disponibile")
                chosen.add(i)
                left -= size

        reserve(i for score, i in ranked if score >= .5 and i not in generic)
        stats = {}
        if self.semantic:
            from .semantic import recall
            # Identifier matches must survive the FTS candidate cap as well.
            for word in query:
                if any(c.isdigit() for c in word):
                    rows = self.db.execute("SELECT rowid FROM search WHERE search MATCH ?",
                                           (f'"{word}"',))
                    reserve(i for i, in rows)
            extra, stats = recall(self.path, question, self.count)
            reserve(extra)

        # A stable subset is cheaper than continually replaying the suffix.
        # Only reuse a compressed view if it contains all required sources.
        if compressed and chosen.issubset(active):
            size = sum(self.db.execute("SELECT length(ids)/4 FROM turns WHERE id=?", (i,))
                       .fetchone()[0] for i in active)
            if size <= min(room, max(4096, room-left)):
                return Selection(active, self.count - len(active), "reuse", stats)

        # Useful but not required: possible instructions in pasted text, then
        # looser matches. Leave a quarter of the room for the next turns.
        useful = [i for i, in self.db.execute("SELECT id FROM turns WHERE pinned=2 ORDER BY id DESC")]
        for i in useful + [i for score, i in ranked if score >= .5]:
            size, = self.db.execute("SELECT length(ids)/4 FROM turns WHERE id=?", (i,)).fetchone()
            if i not in chosen and room - left + size <= room * 3 // 4:
                chosen.add(i)
                left -= size

        # Leave space for several more turns after a forced rebuild.
        target = max(min(2048, room * 2 // 3), room - left)
        for i, size in self.db.execute("SELECT id,length(ids)/4 FROM turns ORDER BY id DESC"):
            if i in chosen:
                continue
            if room - left + size > target:
                break
            chosen.add(i)
            left -= size

        # Avoid re-prefilling most of a long reusable prefix for a small saving.
        if full and room - left > self.total * .75:
            return self._all()
        mode = "semantic" if self.semantic else "selected" if confident else "recent"
        return Selection(sorted(chosen), self.count - len(chosen), mode, stats)

    def read_tokens(self, selection):
        """Only read archived token payloads when the live prefix changes."""
        if not selection.omitted:
            rows = self.db.execute("SELECT ids FROM turns WHERE id<=? ORDER BY id",
                                   (len(selection.turns),))
        else:
            rows = (self.db.execute("SELECT ids FROM turns WHERE id=?", (i,)).fetchone()
                    for i in selection.turns)
        return [t for (blob,) in rows for t in np.frombuffer(blob, dtype="<i4").tolist()]

    def _all(self):
        return Selection(list(range(1, self.count+1)), 0, "full")
