"""
d_tokenizer.py

Dehyphenation and tokenization for the Romansh varieties.

Token boundaries are encoded in the text itself:
  ' '        original whitespace in the source   -> SpaceAfter=Yes
  SENTINEL   boundary inserted by the tokenizer  -> SpaceAfter=No
f_verticalizer.py splits on both to build the CoNLL-U token lines.

Dehyphenation resolves line-break hyphens (artefacts of print typesetting)
using per-variety full-form lexicons at <paths.dict_dir>/<tag>.dict: for each
candidate "prefix-suffix" pair, the joined form is looked up in the lexicon
of the text's variety. If found -> join (remove hyphen); otherwise keep it.
"""

import re
from pathlib import Path

from common import load_wordlist

# Marks a tokenizer-inserted boundary (no space in original text -> SpaceAfter=No).
# A private-use character: it never occurs in real text and, unlike control
# characters such as NUL, is allowed in XML.
SENTINEL = "\ue000"


# =========================================================
# DEHYPHENATION
# =========================================================

# Matches a line-break hyphen followed by a newline:
#   "spiri-\ntual"  ->  groups ("spiri", "tual")
_LINEBREAK_HYPHEN = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿ]+)-\s*\n\s*([A-Za-zÀ-ÖØ-öø-ÿ]+)")

# Matches a hyphen + space before a lowercase continuation
# (newlines already collapsed by OCR/conversion):
#   "spiri- tual"  ->  groups ("spiri", "tual")
_INLINE_HYPHEN = re.compile(
    r"([A-Za-zÀ-ÖØ-öø-ÿ]+)-[ \t]+([a-zà-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ]*)"
)


def _load_lexicons(config: dict) -> dict:
    """
    Load per-variety full-form lexicons from <paths.dict_dir>/<tag>.dict
    (one word form per line; lines beginning with # are ignored).

    Returns
    -------
    dict  canonical tag (as in language_tags) -> frozenset of lowercase forms
    """
    dict_dir = Path(config.get("paths", {}).get("dict_dir", "knowledge_bases"))
    if not dict_dir.is_dir():
        print(
            f"   Warning: Lexicon directory not found: '{dict_dir}' -- dehyphenation skipped"
        )
        return {}

    lexicons = {}
    for lang in config.get("language_tags") or []:
        dict_file = dict_dir / f"{lang}.dict"
        if not dict_file.is_file():
            print(
                f"   Warning: No lexicon found for '{lang}' ({dict_file.name}) -- "
                f"hyphens will be retained for this variety"
            )
            continue
        words, enc = load_wordlist(dict_file)
        lexicons[lang] = words
        print(f"   {lang}: {len(words):,} forms loaded from {dict_file.name} ({enc})")

    return lexicons


def _dehyphenate_text(text: str, lexicon: frozenset) -> tuple:
    """
    Resolve line-break hyphens in a single string using a lexicon lookup.

    For each candidate pair (prefix, suffix):
      - Joined form (prefix + suffix) in lexicon          -> join (soft hyphen).
      - Hyphenated form (prefix + "-" + suffix) in lexicon -> retain (true compound).
      - Neither form in lexicon                            -> retain (unknown, default safe).

    Returns
    -------
    (cleaned_text, n_joined, n_compounds, n_unknown)
    """
    n_joined = 0
    n_compounds = 0
    n_unknown = 0

    def replace(m):
        nonlocal n_joined, n_compounds, n_unknown
        prefix, suffix = m.group(1), m.group(2)
        if (prefix + suffix).lower() in lexicon:
            n_joined += 1
            return prefix + suffix
        elif (prefix + "-" + suffix).lower() in lexicon:
            n_compounds += 1
            return prefix + "-" + suffix
        else:
            n_unknown += 1
            return prefix + "-" + suffix

    text = _LINEBREAK_HYPHEN.sub(replace, text)
    text = _INLINE_HYPHEN.sub(replace, text)
    return text, n_joined, n_compounds, n_unknown


# =========================================================
# TOKENIZATION
# =========================================================


def tokenize_text(text: str) -> str:
    """General tokenization for all Romansh varieties."""
    if not text:
        return text

    # Normalize quotation marks and apostrophes
    text = re.sub(r'["\u201c\u201d«»„\u201f]', '"', text)
    text = re.sub(r"['\u2018\u201a\u201b\u2019`´]", "'", text)

    # Insert SENTINEL (not a space) before punctuation that was attached in the source.
    # Plain spaces already in the text are left untouched: they record SpaceAfter=Yes.
    text = re.sub(r'(?=[,;!?)"…])', SENTINEL, text)
    text = re.sub(r"\.(?=[^a-zà-üA-ZÀ-Ü\d]|$)", SENTINEL + ".", text)
    # Keep runs of periods ("...") together as one token
    text = re.sub(
        rf"\.(?:{SENTINEL}\.)+", lambda m: m.group(0).replace(SENTINEL, ""), text
    )
    text = re.sub(rf"[\s{SENTINEL}]([,])(?=\d)", r"\1", text)
    text = re.sub(r"(?<=\S):(?=\s)", SENTINEL + ":", text)

    # Fix sentinels/spaces in known abbreviations (e.g. "dr ." -> "dr.")
    ABBREVIATIONS = [
        "ca",
        "ex",
        "dr",
        "med",
        "cf",
        "cr",
        "resp",
        "dipl",
        "lic",
        "jur",
        "prof",
        "oec",
        "phil",
        "teol",
        "iur",
        "cuss",
        "guv",
        "naz",
        "reg",
        "sgr",
        "pp",
        "etc",
        "ect",
        "tud",
        "engl",
        "fr",
        "franz",
        "incl",
        "excl",
        "ing",
        "agr",
        "insch",
        "ss",
        "tel",
        "sen",
        "jun",
    ]
    abbr_pattern = (
        r"(?<![a-zà-üA-ZÀ-Ü])("
        + "|".join(ABBREVIATIONS)
        + rf")[\s{SENTINEL}]+\.(?![\w.])"
    )
    text = re.sub(abbr_pattern, r"\1.", text, flags=re.IGNORECASE)

    # Handling 'letter-period' abbreviations (like q.v.d. or p. 12)
    # Remove sentinel/space before a period after a single letter preceded by a non-letter
    text = re.sub(
        rf"([^a-zà-üA-ZÀ-Ü'])([a-zà-üA-ZÀ-Ü])[\s{SENTINEL}]+\.(?!\.)", r"\1\2.", text
    )

    # Handling ordinal numbers with periods. Ensuring numbers followed by periods that are likely ordinals are one token, whereas sentence ending numerals are not

    # Remove sentinel/space between a one or two digit number and a period when followed by a letter (upper or lowercase) or numeral
    # Handles rankings and dates: E. g. 23{SENTINEL}. 12{SENTINEL}. or 4. Plazza
    text = re.sub(
        rf"(\D\d{{1,2}})[\s{SENTINEL}]+\.(?=[\s{SENTINEL}][a-zà-üA-ZÀ-Ü\d])",
        r"\1.",
        text,
    )

    # Handles all other cases where period does not seem to end sentence.
    text = re.sub(rf"(\d)[\s{SENTINEL}]+\.(?=[\s{SENTINEL}][a-zà-ü])", r"\1.", text)

    # Handle co-occurring quotes and apostrophes.
    # Apostrophes between tokens belong to the consonant-adjacent side.
    # Covers complex cases like l'"Engadiner Post" or l' "Engadiner Post"
    text = re.sub(
        r"(?<=[^a-zà-üA-ZÀ-Ü\d])([\'\"\(])(?=[a-zà-üA-ZÀ-Ü\d])", r"\1" + SENTINEL, text
    )
    text = re.sub(r"([\'\"\)])(?![a-zà-üA-ZÀ-Ü\d]|\s?\")", SENTINEL + r"\1", text)
    text = re.sub(
        r"(?i)(?<=[bcdfghklmnpqrstvwxyz])'(?=\"?[a-zà-üA-ZÀ-Ü])", "'" + SENTINEL, text
    )
    text = re.sub(
        r"(?i)(?<=[a-zà-üA-ZÀ-Ü])'(?=[bcdfghklmnpqrstvwxyz])", SENTINEL + "'", text
    )
    text = re.sub(r"(?i)(i|u)'(?=[a-zà-üA-ZÀ-Ü])", r"\1'" + SENTINEL, text)
    text = re.sub(r"(?i)(o)(?='i)", r"\1" + SENTINEL, text)

    # Preserve intentional parentheses within tokens (gendering / morpheme brackets)
    # e.g. scolar( a )s -> scolar(a)s, ( con- )carstgauns -> (con-)carstgauns
    text = re.sub(rf"\([\s{SENTINEL}]*([\w\-]*)[\s{SENTINEL}]*\)(?=\w)", r"(\1)", text)
    text = re.sub(rf"(?<=\w)\([\s{SENTINEL}]*([\w\-]*)[\s{SENTINEL}]*\)", r"(\1)", text)

    # Collapse digit groups separated by a single space/sentinel (big numbers)
    # e.g. "56 000" -> "56000"
    text = re.sub(rf"(\d)[\s{SENTINEL}](?=\d)", r"\1", text)

    # Collapse multiple spaces (sentinel is not \s, so it is unaffected)
    text = re.sub(r" {2,}", " ", text)
    # If a sentinel and a space are adjacent, the space wins (SpaceAfter=Yes)
    text = re.sub(rf"[{SENTINEL} ]*[ ][{SENTINEL} ]*", " ", text)
    text = re.sub(rf"{SENTINEL}{{2,}}", SENTINEL, text)
    return text.strip()


# ---------------------------------------------------------
# VARIETY-SPECIFIC POST-PROCESSORS
# ---------------------------------------------------------


def _exceptions_sursilvan_sutsilvan(text: str) -> str:
    """
    Remove the space AFTER an apostrophe for sursilvan / sutsilvan
    reflexive clitics starting with s'.

    Example: " s' avanzada" -> " s'avanzada"
    """
    return re.sub(
        rf"(?:(?<=^)|(?<=[^a-zà-üA-ZÀ-Ü]))([sS])'[\s{SENTINEL}]+(?=[a-zà-üA-ZÀ-Ü])",
        r"\1'",
        text,
    )


def _exceptions_vallader_puter(text: str) -> str:
    """
    Remove the space after an apostrophe for contracted verb forms that
    are a single orthographic token in Vallader and Puter:

      n' ha(ja)   -> n'ha(ja)   (have.1SG.PRS, Vallader)
      d' he(ja)   -> d'he(ja)   (have.1SG.PRS, Puter)
      d' eir(...) -> d'eir(...) (be.IMP, Puter & Vallader)
    """
    patterns = [
        (r"n", r"ha\w*"),
        (r"d", r"he\w*"),
        (r"d", r"eir\w*"),
    ]
    for prefix, target in patterns:
        pat = rf"(?:(?<=^)|(?<=[^a-zà-üA-ZÀ-Ü])){prefix}'[\s{SENTINEL}]+(?={target}\b)"
        text = re.sub(pat, f"{prefix}'", text, flags=re.IGNORECASE)
    return text


# TODO: redesign. The alias sets below are hard-coded, so a config whose
# canonical tags and unification map share no alias with them silently gets
# no post-processor. Better: name the post-processor per tag in the config
# (e.g. tokenization.postprocessors: {rm-sursilv: sursilvan_sutsilvan}).


# Each entry maps a set of well-known aliases (all lowercase) to the correct
# post-processor. The canonical tag in the config is just another alias here:
# build_postprocessor_map() uses the unification map to find whatever canonical
# tag the current config has chosen for each group.
_VARIETY_GROUPS = [
    (
        {"rm-sursilv", "sursilvan", "rsi"},
        _exceptions_sursilvan_sutsilvan,
    ),
    (
        {"rm-sutsilv", "sutsilvan", "rti"},
        _exceptions_sursilvan_sutsilvan,
    ),
    (
        {"rm-vallader", "vallader", "rvl"},
        _exceptions_vallader_puter,
    ),
    (
        {"rm-puter", "puter", "rpr"},
        _exceptions_vallader_puter,
    ),
    # rm-surmiran / rm-rumgr and their aliases: general tokenizer only
]


def build_postprocessor_map(config: dict) -> dict:
    """
    Return a dict mapping every canonical language tag (spelled as in
    ``language_tags``) to its post-processor function (or None).

    A canonical tag gets a post-processor if it -- or any alias that the
    unification map points to it -- appears in one of _VARIETY_GROUPS.
    This works regardless of which canonical tags the config chooses
    (``rm-sursilv``, ``rsi``, ...), as long as one recognisable alias is
    present in the tag itself or in the unification map.
    """
    canonical_tags = config.get("language_tags") or []
    lang_unification = {
        str(k).lower(): str(v).lower()
        for k, v in (config.get("language_tag_unification") or {}).items()
    }

    # Invert: canonical_tag (lowercase) -> set of aliases that map to it
    aliases_for: dict[str, set] = {tag.lower(): {tag.lower()} for tag in canonical_tags}
    for alias, canonical in lang_unification.items():
        if canonical in aliases_for:
            aliases_for[canonical].add(alias)

    postprocessors: dict = {}
    for canonical in canonical_tags:
        known_aliases = aliases_for[canonical.lower()]
        matched_fn = None
        for group_aliases, fn in _VARIETY_GROUPS:
            if known_aliases & group_aliases:  # non-empty intersection -> match
                matched_fn = fn
                break
        postprocessors[canonical] = matched_fn  # None means general tokenizer only

    return postprocessors
