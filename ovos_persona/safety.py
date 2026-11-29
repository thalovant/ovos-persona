"""Cleaning of text somebody else wrote: a language model's reply, a retrieved document.

Voice clients read markup inside a spoken utterance as SSML, so a reply that
holds ``<prosody volume="silent">``, a long ``<break/>`` or an ``<audio>``
address would change how, or whether, the answer is heard. Everything a handler
returns goes through here before it is spoken or sent on the bus: tags go, no
angle bracket and no ``[[`` is left, no ``://`` or ``www.`` address survives,
control and bidirectional characters become spaces, and no HTML entity is left
for a later reader to find any of these in. A ``<`` or ``>`` that stands next to
a number is said in words; any other is dropped.

Taking the markup out is the job of ``thalovant_skillkit.safety.strip_markup``
when SkillKit 0.41 or later is installed: it says a comparison that stands next
to a number in the words of the reply's language. This package does not
depend on SkillKit. Without it, or with an older one, a smaller rule set here
does the same job and says comparisons in English, only the clearest ones: before
a number, or after a number (alone, or with ``%`` or a degree sign).

What is not markup is not rewritten: no compatibility folding, line breaks are
kept (a caller that speaks the text joins the lines), soft hyphens are deleted
from inside their words, and the zero width characters that ordinary writing
needs stay. The length limit only stops a runaway reply.

A streamed reply arrives in pieces and a tag can be cut between two of them:
``clean_stream`` holds a piece back while a tag or an entity in it is unfinished.
"""
import html
import inspect
import re
import unicodedata
from collections.abc import Iterable, Iterator
from typing import Any, Optional

from ovos_utils.log import LOG

try:
    from thalovant_skillkit.safety import strip_markup as _kit_strip_markup
except Exception:  # not installed, or from before SkillKit 0.38
    _kit_strip_markup = None
if _kit_strip_markup is not None and \
        "lang" not in inspect.signature(_kit_strip_markup).parameters:
    _kit_strip_markup = None  # before 0.41: it drops comparison signs

#: ``meta`` key of a spoken message that says the words are somebody else's.
UNTRUSTED_META_KEY = "thalovant_untrusted"

#: Far beyond any answer meant to be heard; also bounds the work a reply costs.
MAX_ANSWER = 65536
MAX_TAG_PASSES = 8
#: Entities are read until nothing changes, and never more often than this.
MAX_ENTITY_PASSES = 8
#: The whole cleaning is repeated until it settles, at most this often more.
MAX_CLEAN_PASSES = 3
#: How much of an unfinished tag, and how many pieces, a stream holds back.
MAX_HELD_CHARS = 600
MAX_HELD_PIECES = 8

# `<`, a letter, `/`, `!`, `?` or `|`, and a `>` before any other `<`
_BRACKETED = re.compile(r"<[A-Za-z/!?|][^<>]*>")
_BARE_NAME = re.compile(r"[A-Za-z][\w:.-]*\s*")
# names that begin a tag even when only bare words follow them
_SPEECH_TAGS = frozenset(("speak", "break", "prosody", "voice", "audio",
                          "emphasis", "phoneme", "say-as", "lang", "mark"))
# the opening of a tag with its attributes: a ">" in one of their quoted values
# must not end the tag
_TAG_WITH_ATTRIBUTES = re.compile(
    r"<[/!?]?[A-Za-z][\w:.-]*"
    r"(?:\s+[\w:.-]+(?:\s*=\s*(?:\"[^\"<]*\"|'[^'<]*'|[^\s<>\"']*))?)+")
# a tag holding attributes, closed or not: all of it goes, so that no attribute
# name and no address in it is read out. Nothing may stand between the `<` and
# the name ("p < alpha level = 0.05" compares), and a bare word after a value
# is a word of the sentence.
_ATTRIBUTE_TAG = re.compile(
    r"<[/!?]?[A-Za-z][\w:.-]*"
    r"\s+[\w:.-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s<>\"']*)"
    r"(?:\s+[\w:.-]+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s<>\"']*))*\s*/?>?"
)
# a comparison sign with the blanks around it: not part of an arrow or of a run
# of signs. The blanks before it are only taken from where they start: tried from
# every blank of a long run, this would cost the square of its length
_SIGN = re.compile(
    r"(?:(?<![ \t])[ \t]+)?(?<![<>=!-])([<>]=?)(?![<>=]|-(?!\d))[ \t]*")
# a number after the sign, with at most four marks in between: its own sign, an
# "about", a currency, a quote, a bracket or a markdown mark
_BEFORE_A_NUMBER = re.compile(
    r"[ \t]?(?:(?:US\$|[-+\u00b1\u2212~\u2248$€£¥*_\"'(])[ \t]?){0,4}\.?\d")
# a number that ends where the sign begins: alone, or with "%" or a degree sign.
# Digits inside a name ("H2O", "v1.2", "COVID-19") are not one
_AFTER_A_NUMBER = re.compile(
    r"(?<![\w.,-])[-+\u2212]?\d{1,15}(?:[.,]\d{1,15}){0,6}"
    r"[ \t]?(?:%|\u00b0[CF]?)?\)?\Z")
# how far back a number before a sign is looked for
_NUMBER_REACH = 40
_COMPARISON_WORDS = {"<": "less than", ">": "greater than",
                     "<=": "less than or equal to",
                     ">=": "greater than or equal to"}
# fullwidth and small brackets, for the rules above
_WIDE_BRACKETS = str.maketrans("＜＞﹤﹥", "<><>")
# not brackets, but they become one when decomposed and stripped of accents
_BRACKET_LIKE = frozenset("≮≯")
# the first of two brackets, also wide ones, which fold into them: "[[" and "]]"
# are raw phonemes to phoonnx and eSpeak
_DOUBLED = re.compile(
    r"[\[\uff3b\ufe47](?=[\[\uff3b\ufe47])|[\]\uff3d\ufe48](?=[\]\uff3d\ufe48])")
# an ampersand, plain, wide or small, before what could name an entity
_AMPERSAND = re.compile(
    r"([&\uff06\ufe60])(?=[#\uff03\ufe5fA-Za-z\uff21-\uff3a\uff41-\uff5a])")
# a "www." address is a host with a domain, and what hangs on them up to a blank
# or the punctuation that ends a sentence. A label of the host:
_LABEL = (r"[^\s./\\,;:!?()\[\]{}<>\"'\u00ab\u00bb\u2018\u2019\u201c\u201d"
          r"\u3001\u3002\uff0c\uff1b\uff1a\uff01\uff1f\uff08\uff09\u3010\u3011\u300c-\u300f]")
# the whole run of labels. Nothing follows it in the pattern that could send it
# back over the run, which would cost the square of its length
_WWW = re.compile(
    r"(?<![a-z0-9])www[0-9]{0,3}\." + _LABEL + r"+(?:\." + _LABEL + r"+)*",
    re.IGNORECASE)
# how the label that is a domain begins; writing that runs on after it stays
_DOMAIN = re.compile(r"[a-z0-9-]{2,}|(?![\x00-\x7f])" + _LABEL + r"+",
                     re.IGNORECASE)
# what hangs on the domain: to the last character of the word that does not end a
# sentence
_PATH = re.compile(r"[:/?#](?:\S*[^\s.,;:!?)\]'\"])?")
# long runs of blanks make the expressions above slow
_LONG_BLANK = re.compile(r"(\s{16})\s+")

# an entity, also written with a fullwidth or small ampersand or letters
_REFERENCE = re.compile(
    r"[&＆﹠][^\s&＆﹠;；]{1,32}[;；]")
# a decimal reference too long for any character: `int` refuses a few thousand
# digits with a ValueError
_LONG_REFERENCE = re.compile(r"&#[0-9]{9,};?")

# the start of a tag that the next piece of a stream may finish
_OPEN_TAG = re.compile(
    r"<(?:[!?][^<>]*|/?"
    r"|/?[A-Za-z][\w:.-]*(?:\s*/?|\s+[\w:.-]*"
    r"|(?:\s+[\w:.-]+){0,3}?\s+[\w:.-]+\s*=[^<>]*))\Z"
)
# names whose entity can make markup, or is common enough to be cut in two
_ENTITY_NAMES = ("amp", "lt", "gt", "quot", "apos", "nbsp", "AMP", "LT", "GT",
                 "QUOT")
_ENTITY_PREFIXES = sorted({name[:length] for name in _ENTITY_NAMES
                           for length in range(1, len(name) + 1)},
                          key=len, reverse=True)
# the name of a tag that a piece of a stream ends in: "<spe", "</pro"
_OPEN_NAME = re.compile(r"<[/!?]?([A-Za-z][\w:.-]*)\Z")
# a next piece that goes on with such a name and closes the tag there, or begins
# its attributes
_NAME_COMPLETED = re.compile(r"[\w:.-]*(?:\s*/?>|\s+[\w:.-]+\s*=)")
# name characters only, perhaps with the start of an entity that a later piece ends
_NAME_ONLY = re.compile(r"([\w:.-]+)(?:&[#A-Za-z0-9]{0,8})?")
# an entity cut at the end of a piece
_OPEN_ENTITY = re.compile(
    r"&(?:#(?:[xX][0-9A-Fa-f]{0,7}|[0-9]{0,7})|%s)?\Z" % "|".join(_ENTITY_PREFIXES))
# any entity cut in two, whichever character it stands for
_ENTITY_START = re.compile(r"&[#A-Za-z0-9]{0,8}\Z")
_ENTITY_END = re.compile(r"[#A-Za-z0-9]{0,8};")

_NOT_SPOKEN = ("Cc", "Cf", "Cs", "Co")
# invisible characters inside a word: deleted, never a space
_DELETED = frozenset("\u00ad\u180e\u2060\u2061\u2062\u2063\u2064\ufeff")
_JOINERS = "\u200c\u200d"
_ZERO_WIDTH_SPACE = "\u200b"
# fillers a later reader may drop without a trace
_FILLERS = frozenset("\u115f\u1160\u2065\u3164\uffa0")
_ELLIPSIS = "\u2026"


def _skeleton(text: str) -> str:
    """``text`` decomposed, without its marks and invisible format characters."""
    return "".join(c for c in unicodedata.normalize("NFKD", text)
                   if unicodedata.category(c)[0] != "M"
                   and unicodedata.category(c) != "Cf")


def _fold(text: str) -> str:
    """``text`` folded with NFKC, the ellipsis left alone."""
    return _ELLIPSIS.join(unicodedata.normalize("NFKC", part)
                          for part in text.split(_ELLIPSIS))


def _plain_reference(match: "re.Match[str]") -> str:
    found = match.group()
    return found if found.isascii() else unicodedata.normalize("NFKC", found)


def _unescape(text: str) -> str:
    """``text`` with its HTML entities read until none is left, so that no
    later reader finds a tag in it by decoding it once more. Never raises."""
    for _ in range(MAX_ENTITY_PASSES):
        plain = _REFERENCE.sub(_plain_reference, text)
        read = html.unescape(_LONG_REFERENCE.sub(" ", plain))
        if read == text:
            return _break_wide_references(text)
        text = read
    return text.replace("&", "& ")  # nested deeper than any honest text


def _break_wide_references(text: str) -> str:
    """A reference written with a wide or small ampersand and no ``;`` is only
    read by whoever folds the text first: those ampersands are set apart."""
    if "\uff06" not in text and "\ufe60" not in text and "&" not in text:
        return text
    folded = _fold(text)
    # (the long reference first: `html.unescape` raises on one)
    if not _LONG_REFERENCE.search(folded) and html.unescape(folded) == folded:
        return text
    return _AMPERSAND.sub(r"\1 ", text)


def _southeast_asian(char: str) -> bool:
    """Thai, Lao, Myanmar and Khmer mark word breaks with a zero width space."""
    return ("\u0e00" <= char <= "\u0eff" or "က" <= char <= "႟"
            or "ក" <= char <= "\u17ff")


def _keeps_invisible(char: str, before: str, after: str) -> bool:
    """Whether a zero width character belongs to the writing around it. Beside
    ASCII on both sides it could split an address, so there it goes."""
    if not before or before.isspace():
        return False
    if char == _ZERO_WIDTH_SPACE:
        return (bool(after) and not after.isspace()
                and (_southeast_asian(before) or _southeast_asian(after)))
    if not before.isascii() and unicodedata.category(before)[0] in "LMNS":
        return True
    return (bool(after) and not after.isascii()
            and unicodedata.category(after)[0] in "LM")


def _settle(text: str) -> str:
    """Control and other unprintable characters as spaces, soft hyphens gone,
    the zero width characters of ordinary writing kept."""
    if text.isascii() and text.isprintable():
        return text
    out: list = []
    for index, char in enumerate(text):
        if char in "\n\t":
            out.append(char)
        elif char in _DELETED:
            continue
        elif char in _JOINERS or char == _ZERO_WIDTH_SPACE:
            before = out[-1] if out else ""
            if _keeps_invisible(char, before, text[index + 1:index + 2]):
                out.append(char)
            else:
                out.append(" ")
        elif (unicodedata.category(char) in _NOT_SPOKEN or char in _FILLERS
              or ord(char) & 0xFFFE == 0xFFFE or "\ufdd0" <= char <= "\ufdef"):
            out.append(" ")
        else:
            out.append(char)
    return "".join(out)


def _tag_or_words(match: "re.Match[str]") -> str:
    found = match.group()
    inner = found[1:-1]
    name = inner.split(None, 1)[0].lower()
    tag = (inner[0] in "/!?|" or "=" in inner or inner.endswith("/")
           or _BARE_NAME.fullmatch(inner) is not None
           or name in _SPEECH_TAGS or name.startswith("amazon:"))
    return " " if tag else found  # "a<b and c>d" is words between two signs


def _said(match: "re.Match[str]") -> str:
    """The words for a sign with a number next to it; any other is left to be
    dropped. Nothing is guessed from the words around it."""
    text = match.string
    start, end = match.start(), match.end()
    sign_end = match.end(1)
    after_a_number = (
        end < len(text) and text[end] not in "\r\n<>.,;:!?)"
        and _AFTER_A_NUMBER.search(text, max(0, start - _NUMBER_REACH), start))
    if after_a_number or _BEFORE_A_NUMBER.match(text, sign_end):
        return f" {_COMPARISON_WORDS[match.group(1)]} "
    return match.group()


def _own_strip_markup(text: str) -> str:
    """``strip_markup`` without SkillKit: smaller rules, English words."""
    text = _LONG_BLANK.sub(r"\1", text.translate(_WIDE_BRACKETS))
    text = _TAG_WITH_ATTRIBUTES.sub(
        lambda m: "<" + m.group()[1:].replace(">", " "), text)
    for _ in range(MAX_TAG_PASSES):
        # closed tags first, then what is left of one that never closed
        stripped = _ATTRIBUTE_TAG.sub(" ", _BRACKETED.sub(_tag_or_words, text))
        if stripped == text:
            break
        text = stripped
    text = _SIGN.sub(_said, text)
    return "".join(" " if c in "<>" or c in _BRACKET_LIKE else c for c in text)


def _strip_markup(text: str, lang: Optional[str]) -> str:
    skeleton = _skeleton(text)
    if "<" not in skeleton and ">" not in skeleton:
        return text
    if _kit_strip_markup is not None:
        return _kit_strip_markup(text, lang=lang)
    return _own_strip_markup(text)


def _domain_end(host: "re.Match[str]") -> Optional[int]:
    """Where the domain of the run of labels ``host`` ends: in its last label
    that is one, after "www" and a first label. None when there is none."""
    labels = host.group().split(".")
    end = host.end()
    for label in reversed(labels[2:]):
        domain = _DOMAIN.match(host.string, end - len(label), end)
        if domain:
            return domain.end()
        end -= len(label) + 1
    return None


def _without_www(text: str) -> str:
    """``text`` with a blank in place of each ``www.`` address."""
    kept: list = []
    done = seek = 0
    while True:
        host = _WWW.search(text, seek)
        if host is None:
            break
        seek = host.end()
        end = _domain_end(host)
        if end is None:
            continue
        path = _PATH.match(text, end)
        if path:
            end = path.end()
        kept += (text[done:host.start()], " ")
        done = seek = end
    kept.append(text[done:])
    return "".join(kept)


def _drop_www(text: str) -> str:
    """No ``www.`` address is left, also one in wide letters or under marks."""
    if "www" not in _skeleton(text).lower():
        return text

    def one(match: "re.Match[str]") -> str:
        word = match.group()
        dropped = _without_www(word)
        if dropped != word:
            return dropped
        seen = _skeleton(word)
        dropped = _without_www(seen)
        return dropped if dropped != seen else word

    return re.sub(r"\S+", one, text)


def _break_addresses(text: str) -> str:
    """No ``://`` and no ``www.`` address is left, however it is written."""
    text = _drop_www(text)
    if "://" not in _skeleton(text):
        return text
    text = text.replace("://", " ")
    if "://" in _skeleton(text):  # something hides between the marks
        text = "".join(" " if _skeleton(c) in (":", "/") else c for c in text)
    return text


def _clean_once(text: str, lang: Optional[str]) -> str:
    out = _unescape(_settle(text))[:MAX_ANSWER]
    out = _settle(_strip_markup(_settle(out), lang))
    return _break_addresses(_DOUBLED.sub(r"\g<0> ", out))[:MAX_ANSWER]


def clean(text: Any, lang: Optional[str] = None) -> str:
    """``text`` as words, never markup, phoneme syntax or an address.

    ``lang`` is the language of the reply; a comparison sign is said in it when
    SkillKit 0.41 or later is installed. Returns "" for anything that is not
    text, or when nothing but markup was there. A text with nothing to remove
    comes back as it was, unless it holds only blanks. Never raises.
    """
    if not isinstance(text, str):
        return ""
    if len(text) > MAX_ANSWER:
        LOG.warning(f"Reply cut from {len(text)} to {MAX_ANSWER} characters")
        text = text[:MAX_ANSWER]
    out = _clean_once(text.replace("\r\n", "\n"), lang)
    # removing one thing can bring two others together: until nothing changes
    for _ in range(MAX_CLEAN_PASSES):
        again = _clean_once(out, lang) if out != text else out
        if again == out:
            break
        out = again
    return out if out.strip() else ""


def one_line(text: Any) -> str:
    """``text``, already clean, on one line for a voice."""
    return " ".join(text.split()) if isinstance(text, str) else ""


def _inspected(text: str) -> str:
    """``text`` as it is looked at, never as it is sent."""
    return _fold(_unescape(_fold(text)))


def _read_finished(text: str) -> str:
    """``text`` with the entities that are written to their ``;`` read, so that
    an unfinished one they spell ("&amp;#6") shows."""
    for _ in range(MAX_ENTITY_PASSES):
        read = _REFERENCE.sub(
            lambda m: html.unescape(_LONG_REFERENCE.sub(
                " ", _plain_reference(m))), text)
        if read == text:
            break
        text = read
    return text


def _open_length(text: str) -> int:
    """How long the unfinished tag or entity at the end of ``text`` is, or 0."""
    tail = text[-2 * MAX_HELD_CHARS:]
    entity = _OPEN_ENTITY.search(tail)
    if entity:
        return len(tail) - entity.start()
    # "&amp;#" shows "&#" once read; a lone "&" there is a finished "&amp;"
    shown = _read_finished(tail)
    entity = _OPEN_ENTITY.search(shown)
    if entity and len(entity.group()) > 1:
        return len(shown) - entity.start()
    seen = _inspected(tail)
    start = seen.rfind("<")
    if start >= 0 and _OPEN_TAG.match(seen, start):
        return len(seen) - start
    return 0


def _continues_entity(tail: str, piece: str) -> bool:
    """Whether ``piece`` goes on with the entity that ``tail`` ends inside,
    written there or shown by reading it."""
    shown = _read_finished(tail)
    if len(shown) > 1 and shown.endswith("&"):
        shown = ""  # the "&" of a finished "&amp;": the next word stays apart
    for seen in (tail, shown):
        if _ENTITY_START.search(seen) and _ENTITY_END.match(piece):
            return True
        entity = _OPEN_ENTITY.search(seen)
        if not entity:
            continue
        started = seen[entity.start():]
        if started.startswith("&#"):
            if piece[0] in "0123456789abcdefABCDEFxX":
                return True
        elif _OPEN_ENTITY.match(started + piece):
            return True
    return False


def _continues_name(tail: str, piece: str) -> bool:
    """Whether ``piece`` goes on with the tag name that ``tail`` ends in: it ends
    the tag or begins its attributes there, or it is name characters only and
    spells on towards a speech tag ("<spe", "ak"). A word after "<Bob" is
    neither, and stays a word of its own. Both are read as they will be, so
    "ak&gt;" ends a tag as "ak>" does."""
    name = _OPEN_NAME.search(_inspected(tail))
    if not name:
        return False
    seen = _inspected(piece)
    if _NAME_COMPLETED.match(seen):
        return True
    more = _NAME_ONLY.fullmatch(seen)
    if not more:
        return False
    spelled = (name.group(1) + more.group(1)).lower()
    return any(tag.startswith(spelled) for tag in _SPEECH_TAGS)


def _join(held: str, piece: str) -> str:
    if not held:
        return piece
    tail = held[-48:]  # an entity may itself be spelled with entities
    if (held[-1].isspace() or piece[0].isspace()
            or _continues_entity(tail, piece)
            or _continues_name(tail, piece)
            or _inspected(tail).endswith(("<", "</"))):
        return held + piece
    return f"{held} {piece}"


def clean_stream(pieces: Iterable[Any],
                 lang: Optional[str] = None) -> Iterator[str]:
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
        out = clean(text, lang)[:MAX_ANSWER - total]
        total += len(out)
        return out

    blanks = ""  # pieces of blanks only: they go in front of the next words
    for piece in pieces:
        if not isinstance(piece, str) or not piece:
            continue
        if not held and not piece.strip():
            blanks = (blanks + piece)[-MAX_HELD_CHARS:]
            continue
        held = _join(held or blanks, piece)
        blanks = ""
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
