"""Cleaning of text somebody else wrote: a language model's reply, a retrieved document.

Voice clients read markup inside a spoken utterance as SSML, so a reply that
holds ``<prosody volume="silent">``, a long ``<break/>`` or an ``<audio>``
address would change how, or whether, the answer is heard. Everything a handler
returns goes through here before it is spoken or sent on the bus: tags go, no
angle bracket is left, no address survives, and control and bidirectional
characters become spaces.

The steps are those of ``thalovant_skillkit.safety.speakable`` (not a
dependency of this package), with these differences: a text is NFKC folded only
when it holds a bracket or an address, line breaks are kept (a caller that
speaks the text joins the lines), a zero width (non-)joiner that follows a
non-ASCII letter or symbol stays (Persian, Indic scripts, emoji), and the
length limit only stops a runaway reply.

A streamed reply arrives in pieces and a tag can be cut between two of them:
``clean_stream`` holds a piece back while a tag or an entity in it is unfinished.
"""
import html
import re
import unicodedata
from collections.abc import Iterable, Iterator
from typing import Any

from ovos_utils.log import LOG

#: ``meta`` key of a spoken message that says the words are somebody else's.
UNTRUSTED_META_KEY = "thalovant_untrusted"

#: Far beyond any answer meant to be heard; also bounds the work a reply costs.
MAX_ANSWER = 65536
MAX_TAG_PASSES = 8
#: How much of an unfinished tag, and how many pieces, a stream holds back.
MAX_HELD_CHARS = 600
MAX_HELD_PIECES = 8

# `<` followed by a letter, `/`, `!` or `?` and closed by `>`: a tag, a comment,
# a declaration.
_TAG = re.compile(r"<[A-Za-z/!?][^<>]*>")
# a tag holding attributes, closed or not: all of it goes, so that no attribute
# name and no address in it is read out
_ATTRIBUTE_TAG = re.compile(
    r"<\s*[/!?]?\s*[A-Za-z][\w:.-]*"
    r"\s+[\w:.-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s<>\"']*)"
    r"(?:\s+[\w:.-]+(?:\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s<>\"']*))?)*\s*/?>?"
)
# the start of a tag that the next piece of a stream may finish
_OPEN_TAG = re.compile(
    r"<(?:[!?][^<>]*|/?"
    r"|/?[A-Za-z][\w:.-]*(?:\s*/?|\s+[\w:.-]*"
    r"|(?:\s+[\w:.-]+){0,3}?\s+[\w:.-]+\s*=[^<>]*))\Z"
)
# an entity that may turn out to be a bracket, cut at the end of a piece
_OPEN_ENTITY = re.compile(r"&(?:#[xX]?[0-9A-Fa-f]{0,7}|[lLgG][tT]?)?\Z")
# any entity cut in two, whichever character it stands for
_ENTITY_START = re.compile(r"&[#A-Za-z0-9]{0,8}\Z")
_ENTITY_END = re.compile(r"[#A-Za-z0-9]{0,8};")
# long runs of blanks make the expressions above slow
_LONG_BLANK = re.compile(r"(\s{16})\s+")
# not brackets, but they become one when decomposed and stripped of accents
_BRACKET_LIKE = frozenset("\u226e\u226f")
_NOT_SPOKEN = ("Cc", "Cf", "Cs", "Co")
_JOINERS = "\u200c\u200d"
_ELLIPSIS = "\u2026"


def _fold(text: str) -> str:
    """``text`` folded with NFKC, the ellipsis left alone."""
    return _ELLIPSIS.join(unicodedata.normalize("NFKC", part)
                          for part in text.split(_ELLIPSIS))


def _skeleton(text: str) -> str:
    """``text`` decomposed, without its combining marks."""
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if unicodedata.category(c)[0] != "M")


def _folded(text: str) -> str:
    """``text`` folded, its HTML entities read once."""
    text = _fold(text[:MAX_ANSWER])[:MAX_ANSWER]
    if "&" in text:
        text = _fold(html.unescape(text))[:MAX_ANSWER]
    return text


def _holds_markup(text: str) -> bool:
    skeleton = _skeleton(text)
    return "<" in skeleton or ">" in skeleton or "://" in skeleton


def _strip_markup(text: str) -> str:
    text = _LONG_BLANK.sub(r"\1", text)
    for _ in range(MAX_TAG_PASSES):
        stripped = _TAG.sub(" ", _ATTRIBUTE_TAG.sub(" ", text))
        if stripped == text:
            break
        text = stripped
    return "".join(" " if c in "<>" or c in _BRACKET_LIKE else c for c in text)


def _keeps_joiner(text: str, index: int) -> bool:
    """Whether the zero width (non-)joiner at ``index`` belongs to a word: it
    follows a letter, mark, digit or symbol that is not ASCII, so it cannot
    split an address or a tag."""
    before = text[index - 1] if index else ""
    return (bool(before) and not before.isascii()
            and unicodedata.category(before)[0] in "LMNS")


def _unprintable_to_space(text: str) -> str:
    return "".join(
        " " if (char not in "\n\t"
                and unicodedata.category(char) in _NOT_SPOKEN
                and not (char in _JOINERS and _keeps_joiner(text, index)))
        else char
        for index, char in enumerate(text))


def clean(text: Any) -> str:
    """``text`` as words, never markup and never an address.

    Returns "" for anything that is not text, or when nothing but markup was
    there. A text with nothing to remove comes back as it was.
    """
    if not isinstance(text, str):
        return ""
    if len(text) > MAX_ANSWER:
        LOG.warning(f"Reply cut from {len(text)} to {MAX_ANSWER} characters")
        text = text[:MAX_ANSWER]
    folded = _folded(text)
    plain = html.unescape(text) if "&" in text else text
    if _holds_markup(folded) or _holds_markup(plain):
        out = _strip_markup(folded).replace("://", " ")
        if "://" in _skeleton(out):  # something hides between the marks
            out = "".join(" " if c in ":/" else c for c in out)
    else:
        out = plain
    out = _unprintable_to_space(out.replace("\r\n", "\n"))
    if out != text and not out.strip():
        return ""
    return out[:MAX_ANSWER]


def one_line(text: Any) -> str:
    """``text``, already clean, on one line for a voice."""
    return " ".join(text.split()) if isinstance(text, str) else ""


def _open_length(text: str) -> int:
    """How long the unfinished tag or entity at the end of ``text`` is, or 0."""
    tail = text[-2 * MAX_HELD_CHARS:]
    entity = _OPEN_ENTITY.search(tail)
    if entity:
        return len(tail) - entity.start()
    seen = _folded(tail)
    start = seen.rfind("<")
    if start >= 0 and _OPEN_TAG.match(seen, start):
        return len(seen) - start
    return 0


def _join(held: str, piece: str) -> str:
    if not held:
        return piece
    tail = held[-16:]
    if (held[-1].isspace() or piece[0].isspace()
            or (_ENTITY_START.search(tail) and _ENTITY_END.match(piece))
            or _folded(tail).endswith(("<", "</"))):
        return held + piece
    return f"{held} {piece}"


def clean_stream(pieces: Iterable[Any]) -> Iterator[str]:
    """The pieces of a streamed reply, cleaned, in order.

    A piece that ends inside a tag or an entity waits for the next one, so the
    whole tag is removed instead of its halves being read out. Whatever is
    still waiting is cleaned when the stream ends, or after ``MAX_HELD_PIECES``
    pieces or ``MAX_HELD_CHARS`` characters of unfinished tag: it can never
    come out as markup either way.
    """
    held, waiting, total = "", 0, 0

    def release(text: str) -> str:
        nonlocal total
        out = clean(text)[:MAX_ANSWER - total]
        total += len(out)
        return out

    for piece in pieces:
        if not isinstance(piece, str) or not piece:
            continue
        held = _join(held, piece)
        waiting += 1
        if waiting < MAX_HELD_PIECES and 0 < _open_length(held) <= MAX_HELD_CHARS:
            continue
        out = release(held)
        held, waiting = "", 0
        if out:
            yield out
        if total >= MAX_ANSWER:
            LOG.warning(f"Reply stopped at {MAX_ANSWER} characters")
            return
    if held:
        out = release(held)
        if out:
            yield out
