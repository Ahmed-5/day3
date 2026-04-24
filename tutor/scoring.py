"""Response scoring + localised feedback strings.

Keeping feedback as templates (not LLM output) buys us three things:
* deterministic latency well below the 2.5 s budget,
* no model weights in the on-device footprint,
* adult-review-able content — nothing the LLM can hallucinate at a child.

The ``generate_feedback`` function mirrors code-switch: if the child answered
in 'mix', we reply in the dominant language and keep the minor-language
number word verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass

FEEDBACK_TEMPLATES = {
    "great": {
        "en": ["Great job! The answer is {n}.", "Well done — it's {n}!"],
        "fr": ["Bravo! La réponse est {n}.", "Très bien — c'est {n}!"],
        "kin": ["Byiza cyane! Igisubizo ni {n}.", "Warakoze — ni {n}!"],
    },
    "ok": {
        "en": ["Good try. The correct answer is {n}.", "Almost — it's {n}."],
        "fr": ["Bien essayé. La bonne réponse est {n}.", "Presque — c'est {n}."],
        "kin": ["Wageragejeje neza. Igisubizo nyacyo ni {n}.", "Hafi — ni {n}."],
    },
    "hint": {
        "en": ["Let's count together: 1, 2, 3... the answer is {n}.",
               "Look at the picture — there are {n}."],
        "fr": ["Comptons ensemble: 1, 2, 3... la réponse est {n}.",
               "Regarde l'image — il y en a {n}."],
        "kin": ["Reka dubare hamwe: 1, 2, 3... ni {n}.",
                "Reba ishusho — ni {n}."],
    },
}

NUMBER_WORDS = {
    "en": {i: w for i, w in enumerate(["zero","one","two","three","four","five",
                                       "six","seven","eight","nine","ten"])},
    "fr": {i: w for i, w in enumerate(["zero","un","deux","trois","quatre","cinq",
                                       "six","sept","huit","neuf","dix"])},
    "kin": {i: w for i, w in enumerate(["zeru","rimwe","kabiri","gatatu","kane",
                                        "gatanu","gatandatu","karindwi","umunani",
                                        "icyenda","icumi"])},
}


@dataclass
class ScoreResult:
    correct: bool
    partial: bool  # off by 1 or right-digit-wrong-tens, etc
    reply_text: str
    reply_lang: str


def _number_token(n: int, lang: str, minor_lang: str | None) -> str:
    """Render n for the reply, mirroring code-switch if needed."""
    if minor_lang and n in NUMBER_WORDS.get(minor_lang, {}):
        # Child used a minor-language number word. Mirror it once in the reply.
        return f"{NUMBER_WORDS[minor_lang][n]} ({NUMBER_WORDS[lang].get(n, n)})"
    return NUMBER_WORDS[lang].get(n, str(n))


def parse_answer(text: str) -> int | None:
    """Extract an integer from a child's response — tolerant of number words.

    ASR often appends punctuation (e.g. ``\"Trois.\"``, ``\"cinq!\"``). Strip
    it before matching lexicon entries so French/English words still parse.
    """
    import re
    import string

    text = text.strip().lower()
    m = re.search(r"-?\d+", text)
    if m:
        try:
            return int(m.group(0))
        except ValueError:
            return None

    punct = string.punctuation + "«»""…"

    def _strip_piece(s: str) -> str:
        return s.strip(punct).strip()

    pieces: list[str] = []
    for chunk in re.split(r"\s+", text):
        c = _strip_piece(chunk)
        if c:
            pieces.append(c)
    full_clean = _strip_piece(text)

    for lang in ("en", "fr", "kin"):
        for n, word in NUMBER_WORDS[lang].items():
            if full_clean == word or word in pieces:
                return n
    return None


def score(item: dict, raw_response: str, lang: str = "en",
          minor_lang: str | None = None) -> ScoreResult:
    import random
    rng = random.Random(item["id"])
    expected = int(item["answer_int"])
    parsed = parse_answer(raw_response)
    correct = parsed == expected
    partial = (parsed is not None and not correct
               and abs(parsed - expected) == 1)
    bucket = "great" if correct else ("ok" if partial else "hint")
    tpl = rng.choice(FEEDBACK_TEMPLATES[bucket][lang])
    reply = tpl.format(n=_number_token(expected, lang, minor_lang))
    return ScoreResult(correct=correct, partial=partial, reply_text=reply,
                       reply_lang=lang)


__all__ = ["score", "parse_answer", "ScoreResult", "FEEDBACK_TEMPLATES"]
