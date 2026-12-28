"""Compile dictionary terms (see config/keywords.yaml for the syntax) into regexes."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

_LB = r"(?<![A-Za-z0-9_])"
_RB = r"(?![A-Za-z0-9_])"


def term_to_regex(term: str) -> tuple[str, int]:
    """Return (pattern, flags) for one dictionary term."""
    flags = re.IGNORECASE
    if term.startswith("re:"):
        return term[3:], flags
    if term.startswith("cs:"):
        term, flags = term[3:], 0
    wildcard = term.endswith("*")
    body = re.escape(term.rstrip("*"))
    # hyphen first: the space replacement itself contains an escaped hyphen
    body = body.replace(r"\-", r"[\s\-]?").replace(r"\ ", r"[\s\-]+")
    if wildcard:
        body += r"[\w\-]*"
    return _LB + body + _RB, flags


class TermMatcher:
    """Matches any of a list of terms; case-sensitive and insensitive terms are
    compiled into two alternations for speed."""

    def __init__(self, terms: Iterable[str]):
        self.terms = list(terms)
        ci, cs = [], []
        for t in self.terms:
            pat, flags = term_to_regex(t)
            (ci if flags else cs).append(f"(?:{pat})")
        self._ci = re.compile("|".join(ci), re.IGNORECASE) if ci else None
        self._cs = re.compile("|".join(cs)) if cs else None

    def search(self, text: str) -> bool:
        if not isinstance(text, str) or not text:
            return False
        return bool((self._ci and self._ci.search(text)) or (self._cs and self._cs.search(text)))

    def findall(self, text: str) -> list[str]:
        if not isinstance(text, str) or not text:
            return []
        out: list[str] = []
        for rx in (self._ci, self._cs):
            if rx:
                out += [m.group(0) for m in rx.finditer(text)]
        return out

    def __bool__(self) -> bool:
        return bool(self.terms)


@lru_cache(maxsize=512)
def matcher(terms: tuple[str, ...]) -> TermMatcher:
    return TermMatcher(terms)
