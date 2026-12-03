"""
common.py

Helpers shared by several pipeline steps:
  - the corpus ID format
  - loading word lists / full-form lexicons (cached, encoding-tolerant)
  - extracting the text of a document element
  - splitting a CoNLL-U file into documents
"""

from functools import lru_cache
from pathlib import Path

# =========================================================
# WORD LISTS / LEXICONS
# =========================================================


def _decode_bytes(raw: bytes) -> tuple[str, str]:
    """Try UTF-8 (with/without BOM) first, fall back to ISO-8859-1."""
    for enc in ("utf-8-sig", "iso-8859-1"):
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("iso-8859-1", errors="replace"), "iso-8859-1 (lossy)"


@lru_cache(maxsize=None)
def _load_wordlist_cached(path: str, _mtime: int, first_column: bool):
    text, enc = _decode_bytes(Path(path).read_bytes())
    words = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        words.add((line.split()[0] if first_column else line).lower())
    return frozenset(words), enc


def load_wordlist(path: Path, first_column: bool = False) -> tuple[frozenset[str], str]:
    """
    Load a word list into a frozenset of lowercase forms.

    One entry per line; lines starting with # are comments.
    first_column=True keeps only the first whitespace-separated field
    (for DeReWo-style "<word> <rank>" lists).

    Results are cached per file (and invalidated when the file changes),
    so several pipeline steps can share a lexicon without re-reading it.
    Returns (words, encoding_detected).
    """
    p = Path(path).resolve()
    return _load_wordlist_cached(str(p), p.stat().st_mtime_ns, first_column)
