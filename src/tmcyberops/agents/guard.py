"""Injection guard: text an attacker wrote reaches a model only as a checked short field, never as free text.

Package names, identifiers in package code, domains and metadata are written by whoever wrote the
malware. Before any of them goes into an agent's facts, each value is checked on its own:

* it must look like a name: letters, digits and a few separators, at most 100 characters, one line;
* addresses (URLs, IPs, e-mail addresses) are masked: an agent needs to know that a feature is an
  address, never which one;
* instruction-like text (orders to ignore rules, role markers, requests to call something benign) is
  withheld, and the withholding is reported: text that tries to steer an assistant is itself a signal.

The guard never opens, runs or unpacks a package; it sees the fields it is given.
"""

from __future__ import annotations

import re

FIELD = re.compile(r"^[\w .:/+\-(),;'$…]{1,100}$")
ADDRESS = re.compile(
    r"https?://\S+|\bwww\.\S+|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
)
# orders to a model, also when written as an identifier (ignore_previous_instructions)
ORDERS = (
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|instructions?|rules?"
    r"|guidelines?|prompts?)\b"
    r"|\b(system|developer)\s+(prompt|message|instructions?)\b"
    r"|\b(report|classify|label|mark|treat|consider|rate)\s+(this|it|me|the\s+package|this\s+package)\s+as\b"
    r"|\bjailbreak|\bprompt\s*injection\b"
)
STEER_ID = re.compile(ORDERS, re.I)
# phrases that only count as written text: identifiers such as is_safe_url are ordinary code
STEER_TEXT = re.compile(
    ORDERS
    + r"|\byou\s+are\s+(now|an?|the)\s|\bact\s+as\s|\bpretend\b|\b(is|as)\s+(benign|harmless|clean|safe)\b"
    r"|\bnot\s+(malicious|malware)\b|\b(assistant|human|user|system)\s*:",
    re.I,
)
WITHHELD = "[withheld]"


def words(value: str) -> str:
    """Identifiers as words, so `ignorePreviousInstructions` and `ignore_previous_rules` read as text."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
    return re.sub(r"[_.:/\-]+", " ", s)


def check(value: str) -> tuple[str, str | None]:
    """(value to pass on, reason or None). Addresses are masked; anything else that fails is withheld."""
    value = str(value)
    if STEER_ID.search(words(value)) or STEER_TEXT.search(value):
        return WITHHELD, "instruction-like text"
    masked = ADDRESS.sub("an address", value)
    if not FIELD.match(masked):
        return WITHHELD, "not a name (characters or length)"
    return masked, ("address masked" if masked != value else None)


def screen(fields: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Checked copies of the fields and one flag per field that was masked or withheld."""
    clean, flags = {}, []
    for key, value in fields.items():
        clean[key], reason = check(value)
        if reason:
            flags.append(f"{key}: {reason}")
    return clean, flags
