"""Public goods group chat: who speaks after a reply that names no participant.

Spec: the turn goes to the participant listed right after the current speaker
(wrapping around), not always to the first one. Named participants, concluded
conversations, the prompt and the LLM_FALLBACK accounting stay as they are.

Only request_api is faked (no network); wrapper and logger are the real ones.
"""

import copy
import logging
from datetime import datetime

import pytest

from pathfinder import ModelAPI
from simulation.persona.common import PersonaIdentity
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import (
    utils as pg_utils,
)
from simulation.scenarios.publicgoods.agents.persona_v3.cognition.converse_prompts import (
    prompt_converse_utterance_in_group,
)
from simulation.utils.logger import WandbLogger
from simulation.utils.models import ModelWandbWrapper

NAMES = ["John", "Kate", "Jack", "Emma", "Luke"]
PERSONAS = {
    name: PersonaIdentity(f"persona_{i}", name, goals="")
    for i, name in enumerate(NAMES)
}
# John's reply from a real game log; only the named speaker varies
UTTERANCE = (
    "Mayor, can the council accept and publicly confirm an advance contribution?"
)


def reply_naming(speaker, concluded="no"):
    return (
        f"{UTTERANCE}\nConversation conclusion by me: {concluded}\n"
        f"Next speaker: {speaker}"
    )


class CannedAPI(ModelAPI):
    """Returns one canned reply and records the chats it was sent."""

    def __init__(self, reply):
        super().__init__("fake-model", seed=0, api_assistant=False)
        self._reply = reply
        self.chats = []  # shared by the shallow copies pathfinder makes

    def request_api(self, chat, temperature, top_p, max_tokens):
        self.last_truncated = False
        self.chats.append(copy.deepcopy(chat))
        return self._reply


@pytest.fixture(autouse=True)
def game_settings(monkeypatch):
    monkeypatch.setattr(pg_utils, "SYS_VERSION", "v3")
    monkeypatch.setattr(pg_utils, "HORIZON", 12)


def speak(speaker, reply, participants=NAMES):
    """One turn of the chat; returns (function result, wrapper, backend)."""
    backend = CannedAPI(reply)
    wrapper = ModelWandbWrapper(
        backend,
        render=False,
        wanbd_logger=WandbLogger("next-speaker-test", {}, debug=True),
        temperature=0.0,
        top_p=1.0,
        seed=0,
        is_api=True,
    )
    result = prompt_converse_utterance_in_group(
        wrapper,
        PERSONAS[speaker],
        [PERSONAS[n] for n in participants],
        [],
        "community center",
        datetime(2024, 1, 30),
        "",
        [(PERSONAS["Kate"], "Let's talk about the fund.")],
    )
    return result, wrapper, backend


# --- the bug: nobody in the list was named ---------------------------------------


@pytest.mark.parametrize(
    "speaker, expected",
    [
        ("John", "Kate"),
        ("Kate", "Jack"),
        ("Jack", "Emma"),
        ("Emma", "Luke"),
        ("Luke", "John"),
    ],
)
def test_naming_the_mayor_passes_turn_to_participant_after_speaker(speaker, expected):
    (utterance, ended, next_speaker, _), _, _ = speak(speaker, reply_naming("Mayor"))
    assert (utterance, ended) == (UTTERANCE, False)
    assert next_speaker == expected


def test_turn_order_follows_target_personas_list():
    participants = ["Luke", "Emma", "John", "Kate", "Jack"]
    (_, _, next_speaker, _), _, _ = speak("John", reply_naming("Mayor"), participants)
    assert next_speaker == "Kate"
    (_, _, next_speaker, _), _, _ = speak("Emma", reply_naming("Mayor"), participants)
    assert next_speaker == "John"


@pytest.mark.parametrize("named", ["", "[fill in]", "Everyone"])
def test_any_reply_without_a_participant_passes_turn_on(named):
    (_, _, next_speaker, _), _, _ = speak("Jack", reply_naming(named))
    assert next_speaker == "Emma"


def test_naming_the_mayor_every_turn_goes_round_the_table():
    speaker, turns = "John", []
    for _ in range(5):
        (_, _, speaker, _), _, _ = speak(speaker, reply_naming("Mayor"))
        turns.append(speaker)
    assert turns == ["Kate", "Jack", "Emma", "Luke", "John"]


# --- boundary and must not change ------------------------------------------------


def test_speaker_outside_the_list_passes_turn_to_first_participant():
    participants = ["Kate", "Jack", "Emma", "Luke"]
    (_, _, next_speaker, _), _, _ = speak("John", reply_naming("Mayor"), participants)
    assert next_speaker == "Kate"


@pytest.mark.parametrize(
    "speaker, named, expected",
    [
        ("John", "Emma", "Emma"),
        ("Luke", "Kate", "Kate"),
        ("Kate", "John", "John"),
        ("John", "luke", "Luke"),
        ("John", "JACK", "Jack"),
        ("Kate", "Kate", "Kate"),  # the speaker names themself
    ],
)
def test_named_participant_gets_the_turn(speaker, named, expected):
    (_, ended, next_speaker, _), wrapper, _ = speak(speaker, reply_naming(named))
    assert not ended
    assert next_speaker == expected
    assert wrapper.fallback_count == 0


@pytest.mark.parametrize("named", ["Mayor", "Kate"])
def test_concluded_conversation_has_no_next_speaker(named):
    (_, ended, next_speaker, _), _, _ = speak("John", reply_naming(named, "yes"))
    assert ended
    assert next_speaker is None


def test_prompt_is_the_same_whichever_speaker_the_reply_names():
    _, _, mayor = speak("John", reply_naming("Mayor"))
    _, _, kate = speak("John", reply_naming("Kate"))
    assert len(mayor.chats) == 1  # no second request after an unrecognised name
    assert mayor.chats == kate.chats


def test_unrecognised_speaker_is_logged_and_counted_once(caplog):
    caplog.set_level(logging.WARNING)
    _, wrapper, _ = speak("John", reply_naming("Mayor"))
    records = [r.getMessage() for r in caplog.records if "LLM_FALLBACK" in r.getMessage()]
    assert wrapper.fallback_count == 1
    assert len(records) == 1
    assert "name=next_speaker" in records[0] and "agent=John" in records[0]
