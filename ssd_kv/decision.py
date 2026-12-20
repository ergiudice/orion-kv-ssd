"""Local binary relevance model. No text generator, network or model download."""
from functools import lru_cache
import re
import unicodedata

import numpy as np


_STOP = frozenset("""
a ai al alla alle anche che chi ci come con cosa da dal dei del della di e era erano
fare fatto gia gli ha hai abbiamo i il in io la le lo mi nel nella per poi prima quale
quali quando quanto qui ricordami sai se si su sul sulla un una uno tra ultima ultimo
about an and are at can did do does for from how i in is it me my of on or our please
that the this to was were what when where which who with you your
""".split())


def terms(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    return list(dict.fromkeys(t for t in re.findall(r"[^\W_]+", folded)
                              if t not in _STOP and (len(t) > 1 or t.isdigit())))


def features(query, passage):
    q, p = set(query), set(passage)
    overlap = q & p
    codes = {word for word in q if any(c.isdigit() for c in word)}
    pairs = set(zip(passage, passage[1:]))
    phrase = any(pair in pairs for pair in zip(query, query[1:]))
    return [1., len(overlap) / max(1, len(q)), min(len(overlap), 3) / 3,
            bool(codes & p), bool(codes - p), phrase]


# Small, explicit supervision set. Each query has a supporting passage and
# a distractor. Only the six numeric features enter the fitted model.
_EXAMPLES = (
    ("quale colore armadio", "armadio verde", "colore pareti blu"),
    ("budget progetto 42", "progetto 42 costa 90 euro", "budget progetto 41"),
    ("indirizzo ufficio Roma", "ufficio a Roma via Dante", "ufficio Napoli"),
    ("scadenza fattura 243", "fattura 243 entro marzo", "scadenza fattura 242"),
    ("modello a 64k", "misura 64k 3 secondi", "modello a 8k"),
    ("valore alfa", "alfa vale dieci", "valore successivo"),
    ("correzione codice porta", "nuovo codice porta rosso", "porta chiusa"),
    ("numero ordine 885", "885 confermato", "ordine numero 955"),
    ("risultato partita ieri sera", "ieri sera partita vinta", "partita domani"),
    ("numero telefono negozio", "telefono negozio cambiato", "numero civico"),
    ("where is north depot", "depot north", "north wind"),
    ("version v2 build", "build v2 complete", "build v3"),
    ("what is the cost of the blue desk", "blue desk price", "cost of chair"),
    ("server address", "server address localhost", "email contact"),
    ("flight AZ81 gate", "AZ81 gate six", "flight AZ18 gate"),
    ("key maple", "maple key is green", "other key"),
    ("who owns archive backups", "Alice owns backups", "archive folder"),
    ("costo", "costo 20", "domani"),
    ("project v3 migration", "migration v3", "project v1 migration"),
    ("il colore del furgone", "furgone colore giallo", "sole"),
)


@lru_cache(maxsize=1)
def _weights():
    """Fit regularized logistic regression once, only on the first search."""
    rows = [features(terms(q), terms(p)) for q, yes, no in _EXAMPLES for p in (yes, no)]
    x = np.asarray(rows)
    y = np.tile([1., 0.], len(_EXAMPLES))
    w = np.zeros(x.shape[1])
    ridge = np.diag([0.] + [.12] * (len(w) - 1))
    for _ in range(12):
        prob = 1 / (1 + np.exp(-x @ w))
        hessian = (x.T * (prob * (1 - prob))) @ x + ridge
        w -= np.linalg.solve(hessian, x.T @ (prob - y) + ridge @ w)
    return w


def relevance(query, passage):
    """Ranking signal, not a calibrated probability or certificate."""
    return float(1 / (1 + np.exp(-np.dot(features(query, passage), _weights()))))
