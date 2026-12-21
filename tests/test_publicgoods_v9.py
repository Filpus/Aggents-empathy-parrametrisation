"""Public goods v9.0 changes (reports/2026-12-21_propozycja_pakietow_A_B_qwen27b.md).

B1  reflection: every list item of the reply is an insight (split_insights), none truncated.
B2  conversation: markdown around "Conversation conclusion by me:" is cut from the utterance.
A2  a decision that fell back to the default 0 is flagged in log_env.json, with the reason.
A3  code_version.json records the commits that produced a run.
A4  reasoning.jsonl records the month of each call (OllamaAPI and the API models).
A1  OllamaAPI: OLLAMA_TIMEOUT; a request that times out is not repeated.
A5  scripts/run_grid.py: 31 games x talk/nocom, thinking always on, finished games skipped.

Real ModelWandbWrapper, prompts and environment; only request_api / the HTTP client is faked.
"""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import httpx
import pytest
from omegaconf import OmegaConf

from pathfinder import ModelAPI
from simulation.persona.common import (
    PersonaAction,
    PersonaActionHarvesting,
    PersonaIdentity,
)
from simulation.scenarios.publicgoods.agents.persona_v3.cognition import (
    act_prompts,
    converse_prompts as pg_converse,
    utils as pg_utils,
)
from simulation.scenarios.publicgoods.agents.persona_v3.cognition.reflect_prompts import (
    prompt_insight_and_evidence,
)
from simulation.scenarios.publicgoods.environment.env import PublicGoodsConcurrentEnv
from simulation.utils import provenance
from tests.test_publicgoods_decision_prompt import (
    MEMORIES,
    NOW,
    RecordingAPI,
    john,
    make_wrapper,
)
from tests.test_truncation_adversarial import make_ollama, run_gen_find_chain

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import run_grid  # noqa: E402

# the pathfinder module that defines the API models (pathfinder/pathfinder/api.py)
_ollama_error_is_transient = sys.modules[ModelAPI.__module__]._ollama_error_is_transient

NAMES = ["John", "Kate", "Jack", "Emma", "Luke"]
IDS = [f"persona_{i}" for i in range(5)]


@pytest.fixture(autouse=True)
def system_prompt_v3(monkeypatch):
    monkeypatch.setattr(pg_utils, "SYS_VERSION", "v3")
    monkeypatch.setattr(pg_utils, "REASONING", "think_step_by_step")


# --- B1: reflection ----------------------------------------------------------

STATEMENTS = [(datetime(2024, 1, 1), f"Farmer statement number {i}.") for i in range(10)]

# shape of the Opus replies of g01_baseline_talk_opus_v2 (markdown, bullets, decimals)
OPUS_LIKE_REPLY = (
    "**Notes to self (John), after Month 1:**\n\n"
    "1. Full contribution pays: every coin in the fund returns 0.4 coins to me and 2 to the village (because of 1,2).\n"
    "2. Kate and Jack kept their word (because of 3).\n"
    "- Luke gave 0 coins, so trust in him is lower (because of 4,5).\n"
)


def reflect(reply):
    backend = RecordingAPI([reply, "spare"])
    persona = PersonaIdentity("persona_0", "John", goals="")
    return prompt_insight_and_evidence(make_wrapper(backend), persona, STATEMENTS), backend


def test_reflection_keeps_every_item_and_decimals():
    insights, backend = reflect(OPUS_LIKE_REPLY)
    assert backend.calls == 1
    assert insights[-3:] == [
        "Full contribution pays: every coin in the fund returns 0.4 coins to me and 2 to the village",
        "Kate and Jack kept their word",
        "Luke gave 0 coins, so trust in him is lower",
    ]
    assert all(i.strip() for i in insights)
    assert not any(i.strip() in ("1", "**Notes to self (John), after Month 1:**\n\n1") for i in insights)


def test_reflection_numbered_list_gives_one_insight_each():
    insights, _ = reflect("1. A (because of 1)\n2. B (because of 2)\n3. C (because of 3)\n")
    assert insights == ["A", "B", "C"]


def test_reflection_empty_reply_gives_no_insight():
    insights, backend = reflect("")
    assert insights == []
    assert backend.calls == 1


# --- B2: conversation marker ---------------------------------------------------


def converse(reply):
    backend = RecordingAPI([reply, "spare"])
    personas = [PersonaIdentity(i, n, goals="") for i, n in zip(IDS, NAMES)]
    return pg_converse.prompt_converse_utterance_in_group(
        make_wrapper(backend),
        personas[1],
        personas,
        [(datetime(2024, 1, 1), "John contributed 10 coins.")],
        "village",
        datetime(2024, 1, 30),
        "",
        [("John", "Hello everyone.")],
    )[:3]


@pytest.mark.parametrize(
    "marker",
    ["**Conversation conclusion by me**:", "**Conversation conclusion by me:**", "Conversation conclusion by me:"],
)
def test_conversation_marker_is_cut_with_markdown(marker):
    utterance, ended, next_speaker = converse(
        f"Response: Let's each give 20.\n{marker} no\nNext speaker: Jack"
    )
    assert utterance == "Let's each give 20."
    assert ended is False
    assert next_speaker == "Jack"


# --- A2: decision fallback flag ----------------------------------------------


def decide(reply):
    out = {}
    backend = RecordingAPI([reply, "Answer: 19"])
    res, _ = act_prompts.prompt_action_choose_contribution(
        make_wrapper(backend), john(), MEMORIES, "village", NOW, "", list(range(0, 21)), fallback_out=out
    )
    return int(res), out["reason"]


def test_answered_decision_is_not_a_fallback():
    assert decide("Expected contributions of the others: 20\nReason: fair.\nPlan: 20.\nAnswer: 12") == (12, None)


def test_reply_without_answer_is_flagged():
    assert decide("I will contribute 15 coins.") == (0, "unparsed_reply")


def test_answer_without_number_anywhere_is_unparsed():
    assert decide("Reason: unsure.\nAnswer: N/A") == (0, "unparsed_reply")


def test_answer_without_number_but_digits_later_is_flagged():
    # the old parse would read the "20" that follows; the final marker has no number
    assert decide("Reason: unsure.\nAnswer: none of my coins\n(I keep all 20)") == (0, "no_number_after_answer")


def test_fallback_out_is_optional():
    backend = RecordingAPI(["Answer: 4", "spare"])
    res, _ = act_prompts.prompt_action_choose_contribution(
        make_wrapper(backend), john(), MEMORIES, "village", NOW, "", list(range(0, 21))
    )
    assert int(res) == 4


@pytest.mark.parametrize(
    "fallback, twice, used_default, reason",
    [
        (False, False, False, None),
        (True, True, False, "truncated_twice"),
        (True, False, False, "unparsed_reply"),
        (False, False, True, "no_number_after_answer"),
    ],
)
def test_fallback_reason(fallback, twice, used_default, reason):
    assert act_prompts.decision_fallback_reason(fallback, twice, used_default) == reason


def test_env_writes_fallback_columns(tmp_path):
    cfg = OmegaConf.create(
        {
            "num_agents": 5,
            "max_num_rounds": 1,
            "initial_resource_in_pool": 20,
            "multiplier": 2,
            "announce_horizon": True,
            "communication": False,
            "inject_universalization": False,
            "harvesting_order": "concurrent",
        }
    )
    env = PublicGoodsConcurrentEnv(cfg, str(tmp_path), dict(zip(IDS, NAMES)))
    agent, obs = env.reset(seed=0)
    done = set()
    while len(done) < 5:
        if obs.phase == "irrigation fund" and agent not in done:
            stats = {}
            if agent == "persona_4":
                stats = {"decision_fallback": True, "fallback_reason": "truncated_twice"}
            elif agent == "persona_0":
                stats = {"decision_fallback": False, "fallback_reason": None}
            action = PersonaActionHarvesting(agent, "irrigation fund", 0 if stats.get("decision_fallback") else 10, stats=stats, html_interactions="")
            done.add(agent)
        else:
            action = PersonaAction(agent, obs.current_location)
        agent, obs, _, _ = env.step(action)
    rows = {r["agent_id"].iloc[0]: r for r in env.df_acc if r["action"].iloc[0] == "harvesting"}
    assert bool(rows["persona_4"]["decision_fallback"].iloc[0]) is True
    assert rows["persona_4"]["fallback_reason"].iloc[0] == "truncated_twice"
    # no flag in the stats (e.g. no coins to contribute) = not a fallback
    for a in IDS[:4]:
        assert bool(rows[a]["decision_fallback"].iloc[0]) is False
        assert rows[a]["fallback_reason"].iloc[0] is None


# --- A3: code_version.json -----------------------------------------------------


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_code_version_json_records_commits_and_dirty(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pathfinder").mkdir(parents=True)
    for d in (repo, repo / "pathfinder"):
        git(d, "init", "-q")
        git(d, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x")
    (repo / "f.txt").write_text("a")
    git(repo, "add", "f.txt")  # staged change -> dirty
    run_dir = tmp_path / "run"
    rec = provenance.write_code_version(str(run_dir), "v9.0", repo_root=str(repo))
    saved = json.loads((run_dir / "code_version.json").read_text(encoding="utf-8"))
    assert saved == rec
    assert saved["code_version"] == "v9.0"
    assert len(saved["repo_commit"]) == 40 and saved["repo_dirty"] is True
    assert len(saved["pathfinder_commit"]) == 40 and saved["pathfinder_dirty"] is False


def test_code_version_json_without_git(tmp_path):
    rec = provenance.write_code_version(str(tmp_path / "run"), "v9.0", repo_root=str(tmp_path))
    assert rec["repo_commit"] is None and rec["pathfinder_commit"] is None


# --- A4: month in reasoning.jsonl ----------------------------------------------


def read_log(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def test_ollama_log_records_round(tmp_path):
    from tests.test_truncation_adversarial import make_wrapper as make_wrapper_t

    log = tmp_path / "reasoning.jsonl"
    model, _ = make_ollama([("stop", "Answer: 3")], log_path=str(log))
    model.call_round = 4
    run_gen_find_chain(make_wrapper_t(model))
    assert [r["round"] for r in read_log(log)] == [4]


def test_round_defaults_to_none():
    assert ModelAPI("fake", seed=0).call_round is None


def test_run_loop_sets_round_on_every_model(monkeypatch, tmp_path):
    """run.py sets call_round on each distinct base model before every step."""
    import simulation.scenarios.publicgoods.run as pg_run

    src = Path(pg_run.__file__).read_text(encoding="utf-8")
    assert "base_lm.call_round = env.num_round" in src


# --- A1: Ollama timeout ----------------------------------------------------------


def _status_error(code):
    req = httpx.Request("POST", "http://x/api/chat")
    return httpx.HTTPStatusError("e", request=req, response=httpx.Response(code, request=req))


@pytest.mark.parametrize(
    "error, transient",
    [
        (httpx.ConnectError("refused"), True),
        (httpx.ConnectTimeout("t"), True),
        (httpx.ReadTimeout("t"), False),
        (httpx.WriteTimeout("t"), False),
        (httpx.RemoteProtocolError("closed"), True),
        (_status_error(500), True),
        (_status_error(429), True),
        (_status_error(404), False),
        (_status_error(400), False),
    ],
)
def test_which_ollama_errors_are_retried(error, transient):
    assert _ollama_error_is_transient(error) is transient


def test_ollama_timeout_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT", "120")
    model, _ = make_ollama([])
    assert model.timeout == 120.0
    monkeypatch.delenv("OLLAMA_TIMEOUT")
    model, _ = make_ollama([])
    assert model.timeout == 3600.0


def test_ollama_read_timeout_is_not_repeated():
    class TimingOut:
        calls = 0

        def post(self, path, json):
            TimingOut.calls += 1
            raise httpx.ReadTimeout("slow")

    model, _ = make_ollama([])
    model.client = TimingOut()
    with pytest.raises(httpx.ReadTimeout):
        model.request_api([{"role": "user", "content": "hi"}], 0.0, 1.0, 100)
    assert TimingOut.calls == 1


# --- A5: grid runner ---------------------------------------------------------------


@pytest.fixture
def grid():
    return run_grid.load_grid(run_grid.DEFAULT_GRID)


def test_grid_has_31_games_and_two_variants(grid):
    assert sorted(grid["games"]) == list(range(1, 32))
    assert set(grid["variants"]) == {"talk", "nocom"}
    games = run_grid.plan_games(grid, [("ollama-qwen3.5:27b", "qwen27b")], list(grid["games"]), ["talk", "nocom"])
    assert len(games) == 62
    assert len({g.group for g in games}) == 62


def test_g01_matches_the_v8_baseline_overrides(grid):
    (g,) = run_grid.plan_games(grid, [("claude-opus-5-5", "opus")], [1], ["talk"])
    assert g.group == "g01_baseline_talk_opus"
    assert g.overrides == ["experiment=publicgoods_levels", "experiment.level=baseline", "experiment.approach=sentence"]


def test_nocom_adds_no_meeting_and_its_prompt(grid):
    (g,) = run_grid.plan_games(grid, [("m", "m")], [29], ["nocom"])
    assert "experiment.env.communication=false" in g.overrides
    assert "experiment.agent.system_prompt=v3_nocom" in g.overrides
    assert "experiment.level_4=conditional" in g.overrides


def test_command_always_enables_thinking(grid):
    (g,) = run_grid.plan_games(grid, [("ollama-qwen3.5:27b", "qwen27b")], [2], ["talk"])
    cmd = run_grid.build_command(g, python="py", months=12, code_version="v9.0", extra=[])
    assert cmd[:3] == ["py", "-m", "simulation.main"]
    for item in ["llm.thinking=enabled", "llm.path=ollama-qwen3.5:27b", "llm.is_api=true", "code_version=v9.0",
                 "experiment.env.max_num_rounds=12", "group_name=g02_egoist_sentence_talk_qwen27b", "debug=true"]:
        assert item in cmd


def test_child_env_never_switches_thinking_off(monkeypatch):
    monkeypatch.setenv("OLLAMA_NO_THINK_PHASES", "cognition_retrieve")
    env = run_grid.child_env(num_ctx=24576, timeout=900, offline=True)
    assert "OLLAMA_NO_THINK_PHASES" not in env
    assert env["OLLAMA_NUM_CTX"] == "24576"
    assert env["OLLAMA_TIMEOUT"] == "900"
    assert env["HF_HUB_OFFLINE"] == "1"


def test_thinking_override_is_refused(capsys):
    with pytest.raises(SystemExit):
        run_grid.main(["--model", "m", "--extra", "llm.thinking=disabled", "--dry-run"])


@pytest.mark.parametrize(
    "text, expected",
    [("all", list(range(1, 32))), ("1-3,7", [1, 2, 3, 7]), ("31", [31]), (" 2 , 2 ", [2])],
)
def test_parse_numbers(text, expected):
    assert run_grid.parse_numbers(text, list(range(1, 32))) == expected


def test_parse_numbers_rejects_unknown_games():
    with pytest.raises(ValueError):
        run_grid.parse_numbers("30-33", list(range(1, 32)))


@pytest.mark.parametrize(
    "spec, expected",
    [
        ("ollama-qwen3.5:27b=qwen27b", ("ollama-qwen3.5:27b", "qwen27b")),
        ("ollama-qwen3.5:27b", ("ollama-qwen3.5:27b", "qwen3.527b")),
        ("claude-opus-5-5=opus_v2", ("claude-opus-5-5", "opus_v2")),
    ],
)
def test_parse_model(spec, expected):
    assert run_grid.parse_model(spec) == expected


def _write_run(results, group, months, code_version="v9.0", name="dummy-1"):
    d = results / f"publicgoods_{code_version}" / group / name
    d.mkdir(parents=True)
    rows = [{"round": m, "action": "harvesting", "agent_id": a} for m in range(months) for a in IDS]
    rows.append({"round": 0, "action": "utterance"})
    (d / "log_env.json").write_text(json.dumps(rows), encoding="utf-8")
    return d


def test_game_state(tmp_path, grid):
    (g,) = run_grid.plan_games(grid, [("m", "m")], [1], ["talk"])
    assert run_grid.game_state(g, "v9.0", 12, tmp_path) == "todo"
    _write_run(tmp_path, g.group, 5)
    assert run_grid.game_state(g, "v9.0", 12, tmp_path) == "incomplete"
    _write_run(tmp_path, g.group, 12, name="dummy-2")
    assert run_grid.game_state(g, "v9.0", 12, tmp_path) == "done"
    # another code version does not count
    assert run_grid.game_state(g, "v8.0", 12, tmp_path) == "todo"


def test_broken_log_env_counts_as_not_played(tmp_path):
    p = tmp_path / "log_env.json"
    p.write_text("[{", encoding="utf-8")
    assert run_grid.months_played(p) == 0
    assert run_grid.months_played(tmp_path / "missing.json") == 0


def test_queue_runs_only_unfinished_games_and_writes_plan(tmp_path, monkeypatch, grid):
    results = tmp_path / "results"
    monkeypatch.setattr(run_grid, "RESULTS", results)
    _write_run(results, "g01_baseline_talk_fake", 12)
    fake_game = tmp_path / "fake_game.py"
    # stands in for "python -m simulation.main": writes a complete run for its group
    fake_game.write_text(
        "import json, sys, pathlib\n"
        "args = dict(a.split('=', 1) for a in sys.argv[3:] if '=' in a)\n"
        f"d = pathlib.Path({str(results)!r}) / ('publicgoods_' + args['code_version']) / args['group_name'] / 'dummy-x'\n"
        "d.mkdir(parents=True)\n"
        "rows = [{'round': m, 'action': 'harvesting'} for m in range(int(args['experiment.env.max_num_rounds']))]\n"
        "(d / 'log_env.json').write_text(json.dumps(rows))\n",
        encoding="utf-8",
    )
    wrapper = tmp_path / "py_wrapper.py"
    wrapper.write_text(
        "import runpy, sys\n"
        f"sys.argv = [{str(fake_game)!r}] + sys.argv[1:]\n"
        f"runpy.run_path({str(fake_game)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    log_dir = tmp_path / "logs"
    # the fake game reads argv[3:], so the interpreter is "python wrapper" and -m simulation.main are skipped
    monkeypatch.setattr(run_grid, "build_command",
                        lambda game, **kw: [sys.executable, str(wrapper), "-m", "x",
                                            f"code_version={kw['code_version']}", f"group_name={game.group}",
                                            f"experiment.env.max_num_rounds={kw['months']}"])
    code = run_grid.main(["--model", "m=fake", "--games", "1-2", "--variants", "talk",
                          "--concurrent", "2", "--log-dir", str(log_dir)])
    assert code == 0
    status = [json.loads(x) for x in (log_dir / "grid_status.jsonl").read_text().splitlines()]
    assert [s["group"] for s in status] == ["g02_egoist_sentence_talk_fake"]
    assert status[0]["state"] == "done"
    planned = (log_dir / "planned.txt").read_text(encoding="utf-8").split()
    assert planned == ["months=12", "g01_baseline_talk_fake", "g02_egoist_sentence_talk_fake"]


def test_dry_run_prints_commands_and_runs_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_grid, "RESULTS", tmp_path)
    assert run_grid.main(["--model", "ollama-qwen3.5:27b=qwen27b", "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 62
    assert all(l.startswith("[todo] ") and "llm.thinking=enabled" in l for l in lines)
    assert not any(tmp_path.iterdir())


def test_group_names_follow_the_v8_result_names(grid):
    # results of v8.0 / v8.1 on main use these names; analysis matches games by name
    games = run_grid.plan_games(grid, [("m", "opus")], [1, 17, 20, 23, 26, 29], ["talk"])
    assert [g.group for g in games] == [
        "g01_baseline_talk_opus",
        "g17_egoist-vs-full_sentence_talk_opus",
        "g20_egoist-vs-conditional_sentence_talk_opus",
        "g23_full-vs-egoist_sentence_talk_opus",
        "g26_conditional-vs-egoist_sentence_talk_opus",
        "g29_oneofeach_sentence_talk_opus",
    ]


# --- review of 2026-12-21: empty memory, explanations under insights, sampling ---------


def test_no_memories_means_no_reflection_request():
    backend = RecordingAPI(["1. Made up (because of 1)", "spare"])
    persona = PersonaIdentity("persona_0", "John", goals="")
    assert prompt_insight_and_evidence(make_wrapper(backend), persona, []) == []
    assert backend.calls == 0


def test_reflection_keeps_items_after_an_explanation_paragraph():
    # shape of about 25% of the Opus reflections (v8): title, evidence, explanation below
    insights, _ = reflect(
        "# High-Level Insights for Jack\n\n"
        "**1. The fund is borderline for me.** (because of 3, 8)\n"
        "Each coin returns 0.4 coins to me.\n\n"
        "**2. Luke is reliable.** (because of 4)\n\n"
        "He gave 20 every month.\n\n"
        "**3. Promises were kept.** (because of 5)\n"
    )
    assert len(insights) == 3
    assert "0.4 coins" in insights[0]
    assert "Luke is reliable" in insights[1] and "every month" in insights[1]
    assert "Promises were kept" in insights[2]


def test_reflection_still_drops_an_epilogue():
    insights, _ = reflect("1. A (because of 1)\n2. B (because of 2)\n\nLet me know if you need more.")
    assert insights == ["A", "B"]


def test_grid_uses_the_sampling_settings_of_the_producer(grid):
    (g,) = run_grid.plan_games(grid, [("m", "m")], [1], ["talk"])
    cmd = run_grid.build_command(g, python="py", months=12, code_version="v9.0", extra=[])
    assert "llm.temperature=null" in cmd and "llm.top_p=null" in cmd
