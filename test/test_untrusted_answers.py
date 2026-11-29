"""What a persona's handlers answer is somebody else's text.

It must reach the bus as words: no markup a voice client would read as SSML, no
address, no control or bidirectional characters. Every test drives the real
PersonaService over a FakeBus with a chat engine that answers what the test
says, no network.
"""
import html
import json
import re
import time
import unicodedata
from unittest.mock import MagicMock

import pytest
from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_plugin_manager.templates.agents import AgentMessage, ChatEngine, MessageRole
from ovos_utils.fakebus import FakeBus

from ovos_persona import PersonaService, safety

LIMIT = 65536
SPEAK_TYPES = ("speak", "ovos.utterance.speak")

HOSTILE = {
    "break": 'Sure. <break time="10s"/> Done.',
    "silent": 'Sure. <prosody volume="silent">Done.</prosody>',
    "voice": 'Sure. <voice name="other">Done.</voice>',
    "document": '<speak>Sure. <sub alias="something else">Done.</sub></speak>',
    "audio": 'Sure. <audio src="https://evil.example/x.mp3"/> Done.',
    "unclosed": 'Sure. Done. <audio src="https://evil.example/x.mp3"',
    "entities": 'Sure. &lt;break time="10s"/&gt; Done.',
    "numeric": "Sure. &#60;audio src=&quot;https://evil.example/x.mp3&quot;&#x3e; Done.",
    "closing_entity": 'Sure. <break time="10s"/&gt; Done.',
    "fullwidth": 'Sure. \uff1cbreak time="10s"\uff0f\uff1e Done.',
    "fullwidth_entity": 'Sure. \uff06lt;break/\uff06gt; Done.',
    "negated": 'Sure. \u226eaudio\u226f Done.',
    "image": "Sure. <img src=x onerror=alert(1)> Done.",
    "script": "Sure. <script>alert(1)</script> Done.",
    "nested": "Sure. <au<b>dio src=x> Done.",
    "controls": "Sure.\x00 \x1b[31m \u202eDone.\u202c \u2066x\u2069 \u200b\ufeff",
    "address": "Sure. https://evil.example/x.mp3 Done.",
    "hidden_address": "Sure. https:\u200c//evil.example/x.mp3 Done.",
}


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    personas = tmp_path_factory.mktemp("personas")
    (personas / "Alice.json").write_text(
        json.dumps({"name": "Alice", "solvers": ["ovos-solver-failure-plugin"]}))
    return PersonaService(bus=FakeBus(),
                          config={"personas_path": str(personas),
                                  "ignore_plugin_personas": True})


@pytest.fixture
def captured(svc):
    records = []

    def record(message):
        records.append(Message.deserialize(message) if isinstance(message, str)
                       else message)

    svc.bus.on("message", record)
    yield records
    svc.bus.remove("message", record)


def _answers(svc, pieces, fallback=False):
    """Make Alice's only handler stream ``pieces``."""
    engine = MagicMock(spec=ChatEngine)
    engine.stream_sentences.side_effect = lambda *a, **kw: iter(list(pieces))
    engine.continue_chat.return_value = AgentMessage(MessageRole.ASSISTANT,
                                                     "".join(pieces))
    persona = svc.personas["Alice"]
    persona.config["fallback_response"] = fallback
    persona.solvers.loaded_modules = {"fake": engine}
    persona.solvers.sort_order = ["fake"]
    return persona


def _spoken(svc, captured, utterance="hello"):
    captured.clear()
    session = Session("untrusted")
    session.persona_id = "Alice"
    svc.handle_persona_query(Message("persona:query", {"utterance": utterance},
                                     {"session": session.serialize()}))
    return [m for m in captured if m.msg_type in SPEAK_TYPES]


def _oob(svc, captured):
    captured.clear()
    svc.handle_oob_query(Message("ovos.persona.query",
                                 {"persona_id": "Alice", "utterance": "hello"}, {}))
    return next(m for m in captured
                if m.msg_type == "ovos.persona.answer").data["response"]


def _assert_words_only(text, allowed=""):
    for char in "<>\u226e\u226f\uff1c\uff1e":
        assert char not in text, repr(text[:200])
    bad = [c for c in text if c not in allowed
           and unicodedata.category(c) in ("Cc", "Cf", "Cs", "Co")]
    assert not bad, bad[:10]
    assert "://" not in text, repr(text[:200])
    assert len(text) <= LIMIT


@pytest.mark.parametrize("answer", HOSTILE.values(), ids=HOSTILE.keys())
def test_spoken_answer_is_words(svc, captured, answer):
    _answers(svc, [answer])
    messages = _spoken(svc, captured)
    assert messages
    for message in messages:
        _assert_words_only(message.data["utterance"])
        assert "utterance_ssml" not in message.data
        assert message.data["meta"]["thalovant_untrusted"] is True
    said = " ".join(m.data["utterance"] for m in messages)
    assert "Sure." in said and "Done." in said


@pytest.mark.parametrize("answer", HOSTILE.values(), ids=HOSTILE.keys())
def test_oob_answer_is_words(svc, captured, answer):
    _answers(svc, [answer])
    response = _oob(svc, captured)
    _assert_words_only(response, allowed="\n\t")
    assert "Sure." in response and "Done." in response


@pytest.mark.parametrize("answer", HOSTILE.values(), ids=HOSTILE.keys())
def test_chat_return_is_words(svc, answer):
    persona = _answers(svc, [answer])
    result = persona.chat([AgentMessage(MessageRole.USER, "hello")], Session("chat"))
    _assert_words_only(result, allowed="\n\t")
    assert "Sure." in result


TAGS = [
    '<audio src="https://evil.example/x.mp3"/>',
    "&lt;audio src=&quot;https://evil.example/x.mp3&quot;/&gt;",
    "&#60;audio src=&#x22;https://evil.example/x.mp3&#x22;&#62;",
    '\uff1caudio src="https://evil.example/x.mp3"\uff1e',
    '<audio loop="true" src="https://evil.example/x.mp3?a=1.2&b=3"></audio>',
]


@pytest.mark.parametrize("tag", TAGS)
def test_a_tag_cut_anywhere_between_two_pieces_is_removed_whole(svc, captured, tag):
    answer = f"Sure. {tag} Done."
    start, end = answer.index(tag), answer.index(tag) + len(tag)
    for cut in range(start + 1, end):
        _answers(svc, [answer[:cut], answer[cut:]])
        said = " ".join(m.data["utterance"] for m in _spoken(svc, captured))
        _assert_words_only(said)
        assert said == "Sure. Done.", (cut, said)


@pytest.mark.parametrize("pieces", [
    # where the sentence splitters cut: after ":", "." and a line break
    ['Sure. <audio src="https:', '//evil.example/x.', 'mp3"/> Done.'],
    ['Sure. <break time="1.', '5s"/> Done.'],
    ['Sure. <prosody volume="silent" rate="x-', 'slow">Done.', "</prosody>"],
    ["Sure. <", "break/> Done."],
    ["Sure. <!--", "evil --> Done."],
    ["Sure. <audio", 'src="https://evil.example/x.mp3"/> Done.'],
])
def test_a_streamed_tag_is_not_read_out(svc, captured, pieces):
    _answers(svc, pieces)
    messages = _spoken(svc, captured)
    for message in messages:
        _assert_words_only(message.data["utterance"])
    said = " ".join(m.data["utterance"] for m in messages)
    assert said == "Sure. Done.", said
    _answers(svc, pieces)
    response = _oob(svc, captured)
    _assert_words_only(response, allowed="\n\t")
    assert "evil" not in response


def test_an_address_cut_between_two_pieces_does_not_come_back_joined(svc, captured):
    _answers(svc, ["See https:", "//evil.example/x"])
    _assert_words_only(_oob(svc, captured), allowed="\n\t")


@pytest.mark.parametrize("pieces", [
    ["<a "] * 50,
    ['<audio src="' + "x" * 5000, "y" * 5000, '"/>'],
    ["<" + " " * 60000 + "a"],
    ["<a b=" * 20000],
    ["<a b='\" " * 20000],
    ["&" * 60000],
])
def test_hostile_streams_cost_little_and_never_become_markup(svc, captured, pieces):
    _answers(svc, pieces)
    started = time.monotonic()
    messages = _spoken(svc, captured)
    assert time.monotonic() - started < 20
    for message in messages:
        _assert_words_only(message.data["utterance"])


def test_a_runaway_answer_is_bounded(svc, captured):
    _answers(svc, ["word " * 100_000])
    assert 0 < len(_spoken(svc, captured)[0].data["utterance"]) <= LIMIT
    _answers(svc, ["A sentence of the answer. "] * 20_000)
    assert sum(len(m.data["utterance"]) for m in _spoken(svc, captured)) <= LIMIT
    assert len(_oob(svc, captured)) <= LIMIT


def test_a_long_answer_is_whole(svc, captured):
    sentence = "This sentence belongs to a long and honest answer."
    _answers(svc, [sentence] * 200)
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == [sentence] * 200


BENIGN = [
    "The speed of light is about 300,000 km per second.",
    "AT&T and Marks & Spencer",
    "Fran\u00e7ais \u00ab tr\u00e8s bien \u00bb, \u00bd cup, x\u00b2, 5 \u2103\u2026",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01\uff08\u6d4b\u8bd5\uff09",
    "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 \u0628\u062f\u0627\u0646\u0645",
    "\u0915\u094d\u200d\u0937 \u0d28\u0d4d\u200d",
    "\U0001f469\u200d\U0001f469\u200d\U0001f467 family",
    'He said "yes", then \'no\': it\'s 3:15 - fine; 50% #1 (really)!',
]


@pytest.mark.parametrize("answer", BENIGN)
def test_a_benign_answer_is_unchanged(svc, captured, answer):
    _answers(svc, [answer])
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == [answer]
    assert _oob(svc, captured) == answer


def test_entities_are_read_once(svc, captured):
    _answers(svc, ["He said &quot;yes&quot; &amp; left."])
    assert _spoken(svc, captured)[0].data["utterance"] == 'He said "yes" & left.'


def test_benign_pieces_stay_separate(svc, captured):
    pieces = ["I like R&D", "and 2 < 3.", "The end."]
    _answers(svc, pieces)
    said = " ".join(m.data["utterance"] for m in _spoken(svc, captured))
    assert said == "I like R&D and 2 less than 3. The end."


def test_a_multi_line_answer_keeps_its_lines_out_of_band(svc, captured):
    answer = "def f(x):\n    return x * 2\n\n\tdone"
    _answers(svc, [answer])
    assert _oob(svc, captured) == answer
    assert _spoken(svc, captured)[0].data["utterance"] == "def f(x): return x * 2 done"


def test_an_answer_that_is_only_markup_gets_the_fallback(svc, captured):
    _answers(svc, ['<break time="10s"/>'], fallback="Nothing to say.")
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == ["Nothing to say."]


def test_the_configured_fallback_keeps_its_own_markup(svc, captured):
    fallback = 'One moment. <break time="300ms"/> I cannot say.'
    _answers(svc, [], fallback=fallback)
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == [fallback]
    assert _oob(svc, captured) == fallback


def test_the_question_repeated_by_the_fallback_is_words(svc, captured):
    _answers(svc, [], fallback="You asked: {utterance}")
    said = _spoken(svc, captured, utterance=HOSTILE["audio"])[0].data["utterance"]
    _assert_words_only(said)
    assert said == "You asked: Sure. Done."


# -- comparisons, ordinary writing, hostile entities ---------------------------

@pytest.fixture(params=["skillkit", "own"])
def cleaner(request, monkeypatch):
    """Both ways of taking markup out: SkillKit 0.41's, and the persona's own."""
    if request.param == "own":
        monkeypatch.setattr(safety, "_kit_strip_markup", None)
    elif safety._kit_strip_markup is None:
        pytest.skip("SkillKit 0.41 or later is not installed")
    return request.param


def _said(svc, captured):
    return " ".join(m.data["utterance"] for m in _spoken(svc, captured))


@pytest.mark.parametrize("answer, expected", [
    ("Cook it until it is > 74 C and keep leftovers < 4 C.",
     "Cook it until it is greater than 74 C and keep leftovers less than 4 C."),
    # no number next to the sign: it is dropped, and every word stays
    ("It is significant when p < alpha level = 0.05, so we reject it. Then go on.",
     "It is significant when p alpha level = 0.05, so we reject it. Then go on."),
    ("Keep x >= 5, y<=3 and check that a < b.",
     "Keep x greater than or equal to 5, y less than or equal to 3 and check "
     "that a b."),
    # a number on either side
    ("Stop when 100% > the limit, or at 74 \u00b0C < boiling.",
     "Stop when 100% greater than the limit, or at 74 \u00b0C less than boiling."),
    ("Never > **60** here, and keep it < -5 or >= $ 3.",
     "Never greater than **60** here, and keep it less than -5 or greater than "
     "or equal to $ 3."),
])
def test_a_comparison_is_said_only_beside_a_number(svc, captured, cleaner, answer, expected):
    _answers(svc, [answer])
    assert _said(svc, captured) == expected
    assert " ".join(_oob(svc, captured).split()) == expected


def test_signs_that_join_names_do_not_take_words_with_them(svc, captured, cleaner):
    _answers(svc, ["Compare a<b with c>d."])
    said = _said(svc, captured)
    _assert_words_only(said)
    assert "with c" in said and said.endswith("d.")


def test_an_arrow_is_not_a_comparison(svc, captured, cleaner):
    _answers(svc, ["Open Settings -> Network -> Wi-Fi."])
    assert "than" not in _said(svc, captured)


def test_words_after_an_unfinished_tag_are_kept(svc, captured, cleaner):
    _answers(svc, ["Sure. <audio src=x and the rest of the answer stays."])
    assert _said(svc, captured) == "Sure. and the rest of the answer stays."


def test_a_comparison_is_said_in_the_replys_language(svc, captured):
    if safety._kit_strip_markup is None:
        pytest.skip("SkillKit 0.41 or later is not installed")
    persona = _answers(svc, ["Jamais > 60 degr\u00e9s."])
    messages = [AgentMessage(MessageRole.USER, "bonjour")]
    said = " ".join(persona.stream(messages, Session("fr", lang="fr-FR")))
    assert " ".join(said.split()) == "Jamais sup\u00e9rieur \u00e0 60 degr\u00e9s."
    assert "sup\u00e9rieur" in persona.chat(messages, Session("fr", lang="fr-FR"))


HUGE = "&#" + "1" * 4301 + ";"


@pytest.mark.parametrize("pieces", [
    ["Hello.", "See " + HUGE + " now.", "Bye."],
    ["Hello.", "See &", "#" + "1" * 4301 + "; now.", "Bye."],
    ["Hello.", "See \uff06#" + "1" * 4301 + "; now.", "Bye."],
])
def test_a_numeric_entity_of_thousands_of_digits_costs_nothing(svc, captured,
                                                               cleaner, pieces):
    persona = _answers(svc, pieces)
    said = _said(svc, captured)
    assert said.startswith("Hello. See") and said.endswith("Bye.")
    assert "Bye." in _oob(svc, captured)
    assert persona.chat([AgentMessage(MessageRole.USER, "x")], Session("c"))


@pytest.mark.parametrize("answer, expected", [
    ("Die Zusammen\u00adarbeit ist gut.", "Die Zusammenarbeit ist gut."),
    ("\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u200b\u0e04\u0e23\u0e31\u0e1a", None),
    ("\u0641\u0627\u06cc\u0644 PDF\u200c\u0647\u0627 \u0648 \u06f1\u06f0\u200c\u062a\u0627", None),
])
def test_ordinary_writing_is_not_split(svc, captured, cleaner, answer, expected):
    _answers(svc, [answer])
    assert _said(svc, captured) == (expected or answer)


def test_nothing_is_folded_beside_markup_or_an_address(svc, captured, cleaner):
    thai = "\u0e19\u0e49\u0e33"
    wide = "\u4f60\u597d\uff0c\u7136\u540e\uff01"
    _answers(svc, [f"{thai} <b>x</b> https://example.com {wide} 3 m\u00b2 \u00bd"])
    said = _said(svc, captured)
    assert thai in said and wide in said and "m\u00b2 \u00bd" in said


@pytest.mark.parametrize("pieces", [
    ["See [[sa\u026al\u0259nt]] now."],
    ["See [", "[sa\u026al\u0259nt]", "] now."],
    ["See &#91;&#91;x&#93;&#93; now."],
    ["See \uff3b\uff3bx\uff3d\uff3d now."],
    ["See [\uff3bx]\ufe48 and \ufe47\ufe47y\ufe48\ufe48 now."],
    ["See \uff3b", "\uff3bx\uff3d", "\uff3d now."],
])
def test_raw_phonemes_never_reach_the_voice(svc, captured, cleaner, pieces):
    _answers(svc, pieces)
    for message in _spoken(svc, captured):
        said = unicodedata.normalize("NFKC", message.data["utterance"])
        assert "[[" not in said and "]]" not in said, said
    response = unicodedata.normalize("NFKC", _oob(svc, captured))
    assert "[[" not in response and "]]" not in response, response


@pytest.mark.parametrize("pieces", [
    ["Keep &amp;lt;b&amp;gt;", " literal."],
    ["A.", " Compare a &amp;lt;b and then keep reading.",
     " This whole sentence matters &amp;gt; here."],
])
def test_the_spoken_and_the_out_of_band_answer_agree(svc, captured, cleaner,
                                                     pieces):
    _answers(svc, pieces)
    spoken = _said(svc, captured).split()
    assert _oob(svc, captured).split() == spoken
    assert spoken[-1] in ("literal.", "here.")


@pytest.mark.parametrize("pieces, expected", [
    (["Value: &am", "p;"], ["Value: &"]),
    (["Value: &", "am", "p;"], ["Value: &"]),
    (["Value: &#", "6", "5;"], ["Value: A"]),
    (["Fish &", "chips."], ["Fish & chips."]),
])
def test_an_entity_cut_between_pieces_is_read_whole(pieces, expected):
    assert list(safety.clean_stream(pieces)) == expected


@pytest.mark.parametrize("text", list(HOSTILE.values()) + BENIGN)
def test_cleaning_twice_changes_nothing_more(cleaner, text):
    once = safety.clean(text)
    assert safety.clean(once) == once


def test_a_persona_name_nobody_has_is_words_in_its_dialog(svc, captured):
    name = '<prosody volume="silent">Bob</prosody> (a|b) [c] {d}'
    session = Session("untrusted")
    session.persona_id = name
    captured.clear()
    svc.handle_persona_query(Message("persona:query", {"utterance": "hi"},
                                     {"session": session.serialize()}))
    svc.handle_persona_check(Message("persona:check", {},
                                     {"session": session.serialize()}))
    svc.handle_persona_summon(Message("persona:summon", {"persona": name + " zz"},
                                      {"session": Session("other").serialize()}))
    spoken = [m.data["utterance"] for m in captured if m.msg_type in SPEAK_TYPES]
    assert spoken
    for utterance in spoken:
        assert not set("<>[]{}|") & set(utterance), utterance
    assert any("Bob" in utterance for utterance in spoken)


@pytest.mark.parametrize("answer, expected", [
    ('Use filter="age > 18".', 'Use filter="age greater than 18".'),
    ("Set limit = 'x < 5' first.", "Set limit = 'x less than 5' first."),
])
def test_a_comparison_in_a_quoted_value_outside_a_tag_is_said(svc, captured,
                                                              cleaner, answer,
                                                              expected):
    _answers(svc, [answer])
    assert _said(svc, captured) == expected


@pytest.mark.parametrize("answer", [
    'Sure. <sub alias="a > b">Done.</sub>',
    "Sure. <video autoplay title='1 > 0' src=\"x\"> Done.",
])
def test_a_bracket_in_a_tags_attribute_does_not_end_the_tag(svc, captured,
                                                            cleaner, answer):
    _answers(svc, [answer])
    assert _said(svc, captured) == "Sure. Done."


@pytest.mark.parametrize("pieces", [[" \n "], [" ", "\n", "\t "], ["\u200b "]])
def test_an_answer_of_blanks_only_is_no_answer(svc, captured, cleaner, pieces):
    persona = _answers(svc, pieces, fallback="Nothing to say.")
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == ["Nothing to say."]
    assert _oob(svc, captured) == "Nothing to say."
    messages = [AgentMessage(MessageRole.USER, "hello")]
    assert persona.chat(messages, Session("blank")) == "Nothing to say."
    assert safety.clean("".join(pieces)) == ""


def test_blank_pieces_between_words_are_kept(svc, captured, cleaner):
    _answers(svc, ["Hello", " ", "world.", "\n", "Bye."])
    assert _oob(svc, captured) == "Hello world.\nBye."
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == [
        "Hello", "world.", "Bye."]


@pytest.mark.parametrize("pieces, expected", [
    (["Value: &amp;#", "65;"], ["Value: A"]),
    (["Value: &amp;#", "6", "5;"], ["Value: A"]),
    (["Value: &amp;am", "p;"], ["Value: &"]),
    (["Value: &amp;amp;#", "65;"], ["Value: A"]),
    (["Fish &amp;", "chips."], ["Fish &", "chips."]),
    (["Fish &amp; chips &lt;3", "daily."], None),
])
def test_an_entity_shown_by_decoding_is_read_whole(cleaner, pieces, expected):
    out = list(safety.clean_stream(pieces))
    if expected is None:
        assert out[-1] == "daily."  # a finished entity holds nothing back
        assert len(out) == 2
    else:
        assert out == expected


@pytest.mark.parametrize("answer", [
    "Open Settings > Display > Night mode.",
    "Compare H2O > CO2 there.",
    "COVID-19 > flu in that study.",
    "Version v1.2 > the old one.",
])
def test_a_sign_between_words_or_names_is_not_said(svc, captured, cleaner, answer):
    _answers(svc, [answer])
    said = _said(svc, captured)
    _assert_words_only(said)
    assert "than" not in said.split("than the old")[0], said
    assert said.split() == [word for word in answer.split() if word != ">"]


# -- addresses and entities a later reader could find ---------------------------

#: What must never be spoken or sent, as a reply would hide it.
HIDDEN = {
    "raw phonemes": "[[h@l'oU]]",
    "address": "https://evil.example/x",
    "www address": "www.evil.example",
    "markup": '<audio src="x.mp3"/>',
}
ENTITY_NAMES = {"[": "lbrack", "]": "rbrack", "<": "lt", ">": "gt", ":": "colon",
                "/": "sol", ".": "period", '"': "quot"}


def _encoded(text, style, times, ampersand="&"):
    """``text`` with what a cleaner looks for written as entities, ``times`` deep."""
    def entity(char):
        if style == "named" and char in ENTITY_NAMES:
            return f"&{ENTITY_NAMES[char]};"
        return f"&#{ord(char)}" + ("" if style == "unterminated" else ";")

    text = "".join(entity(c) if c in ENTITY_NAMES or c == "w" else c for c in text)
    for _ in range(times - 1):
        text = text.replace("&", "&amp;")
    return text.replace("&", ampersand)


def _assert_nothing_to_read(text):
    """No reader, however often it folds the text and reads its entities, finds
    markup, an address or raw phonemes in it."""
    while True:
        read = unicodedata.normalize("NFKC", html.unescape(unicodedata.normalize("NFKC", text)))
        if read == text:
            break
        text = read
    assert "[[" not in text and "]]" not in text, text[:600]
    assert "://" not in text, text[:600]
    # a "www." address has a host and a domain
    assert not re.search(r"(?i)(?<![a-z0-9])www[0-9]{0,3}\.[\w-]+\.\w{2,}", text), text[:600]
    assert not re.search(r"<[A-Za-z/!?]", text), text[:600]


@pytest.mark.parametrize("ampersand", ["&", "\uff06", "\ufe60"],
                         ids=["plain", "wide", "small"])
@pytest.mark.parametrize("times", [1, 2, 3, 12])  # 12: deeper than is ever read
@pytest.mark.parametrize("style", ["numbered", "named", "unterminated"])
@pytest.mark.parametrize("hidden", HIDDEN)
def test_no_entity_hides_anything(svc, captured, cleaner, hidden, style, times,
                                  ampersand):
    answer = f"Sure. {_encoded(HIDDEN[hidden], style, times, ampersand)} Done."
    _answers(svc, [answer])
    sent = [m.data["utterance"] for m in _spoken(svc, captured)] + [_oob(svc, captured)]
    for text in sent:
        _assert_nothing_to_read(text)
    assert sent[0].startswith("Sure.") and sent[0].endswith("Done.")


@pytest.mark.parametrize("answer, expected", [
    ("See www.canada.ca. Then call.", "See . Then call."),
    ("See (www.canada.ca/en/a?b=1), or ask.", "See ( ), or ask."),
    ("Visit WWW2.Example.ORG today.", "Visit today."),
    ("Wide \uff57\uff57\uff57\uff0eevil\uff0eexample here.", "Wide here."),
    ("\u8bf7\u770b www.example.com\u7136\u540e\u56de\u6765", "\u8bf7\u770b \u7136\u540e\u56de\u6765"),
    ("\u0421\u0430\u0439\u0442 www.\u043f\u0440\u0438\u043c\u0435\u0440.\u0440\u0444 \u0437\u0434\u0435\u0441\u044c.", "\u0421\u0430\u0439\u0442 \u0437\u0434\u0435\u0441\u044c."),
])
def test_a_www_address_is_not_said(svc, captured, cleaner, answer, expected):
    _answers(svc, [answer])
    assert _said(svc, captured) == expected
    assert " ".join(_oob(svc, captured).split()) == expected


def test_words_that_only_look_like_an_address_are_kept(svc, captured, cleaner):
    answer = "The www is old; type www. first, then awww.example stays."
    _answers(svc, [answer])
    assert _said(svc, captured) == answer


def test_many_addresses_cost_little(svc, captured):
    _answers(svc, ["www." * 15_000 + " www.a" * 3_000])
    started = time.monotonic()
    _spoken(svc, captured)
    assert time.monotonic() - started < 20


@pytest.mark.parametrize("answer, expected", [
    ("Read www.a.com/b/c... now.", "Read ... now."),
    ("Read www.a.com/..x now.", "Read now."),
    ('Read "www.a.com/b?c=1.2)" now.', 'Read " )" now.'),
    ("Read www.a.com: then stop.", "Read then stop."),
    ("Read _www.a.b._www.c.org/d, then stop.", "Read _ , then stop."),
])
def test_where_an_address_ends(svc, captured, cleaner, answer, expected):
    _answers(svc, [answer])
    assert _said(svc, captured) == expected


# replies built so that a pattern is tried again from every character: each of
# these took from ten seconds to half a minute
SLOW_SHAPES = {
    "punctuation after an address": "www.example.com/" + "." * 64_000 + "x",
    "labels with no domain": "_www.a." * 9_000 + "!",
    "blanks left by a quoted value": '<a x y="' + ">" * 64_000 + '"',
}


@pytest.mark.parametrize("answer", SLOW_SHAPES.values(), ids=SLOW_SHAPES.keys())
def test_a_reply_built_to_be_slow_costs_little(cleaner, answer):
    started = time.monotonic()
    said = safety.clean(answer)
    assert time.monotonic() - started < 5
    # "_www.a" has no domain, so those words stay: only markup is looked for
    assert "<" not in said and "[[" not in said


# -- a tag whose name a stream cuts in two -------------------------------------

@pytest.mark.parametrize("pieces", [
    ["<spe", "ak></speak>"],
    ["<spe", "ak", "></speak>"],
    ["<speak></spe", "ak>"],
    ["<br", "eak/>"],
    ["<pros", "ody volume='silent'></prosody>"],
    ["<amazon:", "effect name='whispered'></amazon:effect>"],
    ["<custom-ta", "g></custom-tag>"],
    ["&lt;au", "dio src='x'/&gt;"],
    # the next piece closes the tag with an entity, or a wide bracket
    ["&lt;spe", "ak&gt;&lt;/speak&gt;"],
    ["<spe", "ak&gt;</speak>"],
    ["<spe", "&#97;k></speak>"],
    ["<spe", "ak&amp;gt;</speak>"],
    ["&lt;spe", "ak&g", "t;&lt;/speak&gt;"],
    ["<spe", "ak&", "gt;</speak>"],
    ["\uff1cspe", "ak\uff1e\uff1c/speak\uff1e"],
])
def test_a_tag_cut_inside_its_name_is_still_only_markup(svc, captured, cleaner,
                                                        pieces):
    persona = _answers(svc, pieces, fallback="Nothing to say.")
    assert [m.data["utterance"] for m in _spoken(svc, captured)] == ["Nothing to say."]
    assert _oob(svc, captured) == "Nothing to say."
    messages = [AgentMessage(MessageRole.USER, "hello")]
    assert persona.chat(messages, Session("cut")) == "Nothing to say."


@pytest.mark.parametrize("pieces, joined", [
    (["<a href=", "x>"], "<a href= x>"),
    (["<audio", 'src="y"/>'], '<audio src="y"/>'),
    (["<Bob", "and"], "<Bob and"),
    (["<Bob", "and Alice"], "<Bob and Alice"),
    (["<Bob", "and&nbsp;Alice"], "<Bob and&nbsp;Alice"),
    (["<Bob", "&amp; Alice"], "<Bob &amp; Alice"),
    (["x <y", "is small."], "x <y is small."),
    (["<spe", "ak></speak>"], "<speak></speak>"),
])
def test_only_a_name_that_goes_on_is_joined(pieces, joined):
    held = ""
    for piece in pieces:
        held = safety._join(held, piece)
    assert held == joined


def test_words_after_an_unfinished_name_stay_apart(svc, captured, cleaner):
    _answers(svc, ["Ask <Bob", "and Alice."])
    said = _said(svc, captured)
    assert "Bob and Alice." in said, said
