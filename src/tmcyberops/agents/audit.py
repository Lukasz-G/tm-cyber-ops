"""The auditor: code that checks every answer a model gives before it is stored or shown.

An answer is a JSON object with one entry per case id. The auditor rejects it, with reasons the model
gets back once, when:

* it is not such an object, misses a case, answers a case nobody asked about, or uses a value outside a
  field's allowed set;
* a text field is longer than its word limit;
* a number in a text is not among the numbers of the facts the model was given (it may not round,
  compute or invent numbers);
* a stated direction contradicts its numbers ("fell from 61.2 to 70.4");
* it rounds in words ("about", "roughly"), calls features malware indicators, or writes an address.

The auditor cannot change an answer, only reject it.
"""

from __future__ import annotations

import json
import re

NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)")
FELL = r"fell|dropped|declined|decreased|sank|slipped|went down|worsened"
ROSE = r"rose|climbed|increased|improved|recovered|went up|grew"
DIRECTION = re.compile(
    rf"\b(?P<verb>{FELL}|{ROSE})\b[^.;]{{0,30}}?\bfrom\s+(?P<a>\d+(?:\.\d+)?)\s*%?\s+to\s+(?P<b>\d+(?:\.\d+)?)",
    re.I,
)
BANNED = re.compile(
    r"\bmalware\s+indicators?\b|\bindicators?\s+of\s+malware\b|\b(about|around|roughly|approximately|nearly|almost)"
    r"\s+\d|~\s*\d|\bhttps?://|\b\d{1,3}(?:\.\d{1,3}){3}\b|[\w.+-]+@[\w-]+\.\w",
    re.I,
)


def parse(text: str) -> dict | None:
    """The last complete JSON object in a model's answer: code fences and text around it are ignored,
    and a model that corrects itself ("Corrected answer: {...}") is taken at its last word."""
    decoder, found = json.JSONDecoder(), None
    i = text.find("{")
    while i >= 0:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = text.find("{", end)
    return found


def numbers(text: str) -> set[float]:
    return {float(x) for x in NUMBER.findall(text)}


def check_text(text: str, facts: str, words: int) -> list[str]:
    reasons = []
    n = len(text.split())
    if n > words:
        reasons.append(f"{n} words (at most {words})")
    unknown = sorted(numbers(text) - numbers(facts))
    if unknown:
        reasons.append("numbers not in the facts: " + ", ".join(f"{x:g}" for x in unknown[:5]))
    for m in DIRECTION.finditer(text):
        a, b = float(m["a"]), float(m["b"])
        fell = re.fullmatch(FELL, m["verb"], re.I) is not None
        if (fell and a <= b) or (not fell and a >= b):
            reasons.append(f"'{m.group(0)}' contradicts its numbers")
    bad = BANNED.search(text)
    if bad:
        reasons.append(f"not allowed: '{bad.group(0)}'")
    return reasons


def check(
    answer: dict | None,
    cases: list[str],
    enums: dict[str, set[str]],
    texts: list[str],
    words: int,
    facts: str,
) -> list[str]:
    """Reasons the answer fails; empty if it passes."""
    if answer is None:
        return ["not a JSON object"]
    reasons = []
    missing = [c for c in cases if c not in answer]
    extra = [c for c in answer if c not in cases]
    if missing:
        reasons.append("missing cases: " + ", ".join(missing))
    if extra:
        reasons.append("unknown cases: " + ", ".join(map(str, extra)))
    for c in cases:
        entry = answer.get(c)
        if c in missing:
            continue
        if not isinstance(entry, dict):
            reasons.append(f"{c}: not an object")
            continue
        for field, allowed in enums.items():
            if entry.get(field) not in allowed:
                reasons.append(f"{c}.{field}: {entry.get(field)!r} not one of {sorted(allowed)}")
        for field in texts:
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                reasons.append(f"{c}.{field}: missing text")
                continue
            reasons += [f"{c}.{field}: {r}" for r in check_text(value, facts, words)]
    return reasons
