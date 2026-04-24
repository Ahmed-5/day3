"""KIN / FR / EN / mixed language detection for short child responses.

A 6-year-old answering a math question typically produces one of:

* a single number word  (``"five"``, ``"cinq"``, ``"gatanu"``)
* a short phrase        (``"it's five"``, ``"ni eshanu"``, ``"c'est cinq"``)
* a code-switched mix   (``"it's gatanu"``, ``"cinq apples"``)

Running a full language-ID model for this is overkill and busts the 75 MB
budget.  Instead we use lexicon-based scoring on three hand-tuned number +
stop-word lists, with a character n-gram tiebreaker.  Total footprint: the
lists below.

Returns one of: ``"kin"``, ``"fr"``, ``"en"``, or ``"mix"`` when the lexicon
signal comes from two or more languages.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

# Number words 0..20 (plus a handful of common misspellings from child ASR)
EN_NUMBERS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "tu", "tree",
    "fo", "fi", "siks", "sev", "et", "naine", "tweny", "twewenti",
}
FR_NUMBERS = {
    "zero", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit",
    "neuf", "dix", "onze", "douze", "treize", "quatorze", "quinze", "seize",
    "dix-sept", "dix-huit", "dix-neuf", "vingt",
}
KIN_NUMBERS = {
    "zeru", "rimwe", "kabiri", "gatatu", "kane", "gatanu", "gatandatu",
    "karindwi", "umunani", "icyenda", "icumi", "cumi", "cumi-na-rimwe",
    "makumyabiri", "eshanu", "eshesha", "eshatu", "esheshatu",
    "zingahe", "angahe",  # common in stems
}

EN_STOPS = {
    "is", "it", "its", "it's", "the", "and", "how", "many", "plus", "minus",
    "equals", "apples", "goats", "mangoes", "tomatoes", "beans", "drums",
    "cows", "books", "pencils", "bananas", "cookies",
}
FR_STOPS = {
    "c'est", "cest", "plus", "moins", "egale", "est", "combien", "et",
    "ca", "ça", "fait", "total", "reste", "donne", "partagent", "acheter",
    "coute", "coûte", "maman", "enfants", "trois", "combien", "recoit",
    "recoit-il", "elle", "un", "une", "combien", "si", "panier",
    "pommes", "cheves", "chevres", "mangues", "tomates", "haricots",
    "tambours", "vaches", "livres", "crayons", "bananes", "biscuits",
}
KIN_STOPS = {
    "ni", "na", "cyangwa", "zingahe", "angahe", "ihene", "imyembe", "inyanya",
    "ibishyimbo", "ingoma", "inka", "ibitabo", "amakaramu", "amatoke",
    "amabiskwi", "pome",
}


@dataclass
class LangScore:
    kin: float = 0.0
    fr: float = 0.0
    en: float = 0.0

    def best(self) -> tuple[str, float]:
        s = [("kin", self.kin), ("fr", self.fr), ("en", self.en)]
        s.sort(key=lambda kv: -kv[1])
        return s[0]


def _strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    )


def _tokenise(text: str) -> list[str]:
    text = _strip_accents(text.lower().strip())
    return [t for t in re.split(r"[\s,.\?!]+", text) if t]


def _score_token(tok: str) -> LangScore:
    s = LangScore()
    if tok in KIN_NUMBERS or tok in KIN_STOPS:
        s.kin += 1.0
    if tok in FR_NUMBERS or tok in FR_STOPS:
        s.fr += 1.0
    if tok in EN_NUMBERS or tok in EN_STOPS:
        s.en += 1.0
    if s.kin + s.fr + s.en == 0.0:
        # Character-trigram tiebreaker for anything unknown
        if any(t in tok for t in ("mw", "ny", "ng", "rwa", "kwa")):
            s.kin += 0.3
        if any(t in tok for t in ("eu", "oui", "ç", "que")):
            s.fr += 0.3
        if any(t in tok for t in ("th", "wh", "ing", "ty")):
            s.en += 0.3
    return s


def detect(text: str) -> str:
    """Return one of 'kin', 'fr', 'en', 'mix', or 'unknown'."""
    tokens = _tokenise(text)
    if not tokens:
        return "unknown"
    agg = LangScore()
    for t in tokens:
        s = _score_token(t)
        agg.kin += s.kin; agg.fr += s.fr; agg.en += s.en
    if agg.kin == agg.fr == agg.en == 0.0:
        return "unknown"
    # code-switch detection: two or more langs score > 0 with a roughly even split
    votes = [v for v in (agg.kin, agg.fr, agg.en) if v > 0]
    if len(votes) >= 2 and min(votes) / max(votes) >= 0.4:
        return "mix"
    best, _ = agg.best()
    return best


def dominant_and_minor(text: str) -> tuple[str, str | None]:
    """For ``"it's gatanu"`` return ('kin', 'en') — the dominant language plus
    the one whose number-word was kept verbatim.  Used by the feedback
    generator to mirror the child's code-switch."""
    tokens = _tokenise(text)
    agg = LangScore()
    per_tok: list[tuple[str, str | None]] = []
    for t in tokens:
        s = _score_token(t)
        agg.kin += s.kin; agg.fr += s.fr; agg.en += s.en
        if s.kin >= max(s.fr, s.en) and s.kin > 0:
            per_tok.append((t, "kin"))
        elif s.fr >= max(s.kin, s.en) and s.fr > 0:
            per_tok.append((t, "fr"))
        elif s.en >= max(s.kin, s.fr) and s.en > 0:
            per_tok.append((t, "en"))
        else:
            per_tok.append((t, None))
    # Pure digits / punctuation-only answers score 0 for every language.
    # ``best()`` would arbitrarily pick ``kin`` (first key); treat as unknown
    # so callers (e.g. the demo) fall back to the learner's selected UI lang.
    if agg.kin == agg.fr == agg.en == 0.0:
        return "unknown", None
    dom, _ = agg.best()
    minor = None
    for _, l in per_tok:
        if l and l != dom:
            minor = l
            break
    return dom, minor


__all__ = ["detect", "dominant_and_minor"]


if __name__ == "__main__":
    cases = [
        ("five", "en"),
        ("cinq", "fr"),
        ("gatanu", "kin"),
        ("it's five", "en"),
        ("c'est cinq", "fr"),
        ("ni gatanu", "kin"),
        ("it's gatanu", "mix"),
        ("cinq apples", "mix"),
        ("", "unknown"),
        ("asdf", "unknown"),
    ]
    for text, expected in cases:
        got = detect(text)
        ok = "ok" if got == expected else "MISS"
        print(f"  [{ok}] detect({text!r}) = {got} (expected {expected})")
