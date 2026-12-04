from __future__ import annotations

import itertools
import re

_HAN = (
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f"
)
_WORDS = re.compile(rf"([{_HAN}]+)|((?:(?![{_HAN}])\w)+)")
_ACRONYM_BOUNDARY = re.compile(r"([A-Z])([A-Z][a-z])")
_CAMEL_BOUNDARY = re.compile(r"([a-z0-9])([A-Z])")


def tokenize_fts(content: str) -> str:
    tokens: list[str] = []
    for han, word in _WORDS.findall(content):
        if han:
            tokens.extend(han)
            tokens.extend(left + right for left, right in itertools.pairwise(han))
            continue

        split = _ACRONYM_BOUNDARY.sub(r"\1 \2", word)
        split = _CAMEL_BOUNDARY.sub(r"\1 \2", split)
        parts = split.replace("_", " ").casefold().split()
        tokens.extend(parts)
        if len(parts) > 1:
            tokens.append("".join(parts))
    return " ".join(tokens)
