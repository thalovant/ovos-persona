"""What a persona's handlers answer is somebody else's text.

It must reach the bus as words: no markup a voice client would read as SSML, no
address, no control or bidirectional characters. Every test drives the real
PersonaService over a FakeBus with a chat engine that answers what the test
says, no network.
"""
import json
import time
import unicodedata
from unittest.mock import MagicMock

import pytest
from ovos_bus_client.message import Message
from ovos_bus_client.session import Session
from ovos_plugin_manager.templates.agents import AgentMessage, ChatEngine, MessageRole
from ovos_utils.fakebus import FakeBus

from ovos_persona import PersonaService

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
    assert said == "I like R&D and 2 3. The end."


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
