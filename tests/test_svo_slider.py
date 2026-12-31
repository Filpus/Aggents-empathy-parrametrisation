"""SVO test of the level prompts: scoring, the run on our own vLLM server, the cluster job. No network, no GPU."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from analysis import svo_slider
from test_slurm_grid_vllm import submit, write_program  # noqa: F401  (submit is a fixture)

QWEN = "qwen-3.6-27b"


def choices(alpha):
    """The allocations of an agent that maximises (1 - alpha) * own + alpha * other."""
    best = [max(zip(*pairs), key=lambda p: (1 - alpha) * p[0] + alpha * p[1]) for pairs in svo_slider.ITEMS.values()]
    return zip(*best)


@pytest.mark.parametrize("alpha, angle, name", [(0.4, 37.09, "prosocial"), (0.8, 61.39, "altruist")])
def test_angles_of_the_ideal_types(alpha, angle, name):
    # Murphy et al. 2011: a perfect altruist has 61.39 degrees
    got = svo_slider.svo_angle(*choices(alpha))
    assert got == pytest.approx(angle, abs=0.01)
    assert svo_slider.category(got) == name


def test_there_are_960_different_questions():
    assert len(set(svo_slider.cells())) == len(svo_slider.cells()) == 960


@pytest.mark.parametrize("reply, choice", [("Reason: 9 coins\nAnswer: 4", 4), ("**Answer:** 7", 7), ("Answer: 12", None), ("", None), (None, None)])
def test_unreadable_reply_is_a_missing_answer(reply, choice):
    assert svo_slider.parse_choice(reply) == choice


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A stand-in for `vllm serve`: replies come from server.answer(request number) -> (HTTP code, text)."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with httpd.lock:
                httpd.requests.append(body)
                code, text = httpd.answer(len(httpd.requests))
            message = {"role": "assistant", "content": text, "reasoning": "thinking"}
            data = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            } if code == 200 else {"error": {"message": text}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.lock, httpd.requests = threading.Lock(), []
    httpd.answer = lambda n: (200, "Reason: x\nAnswer: 3")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("VLLM_BASE_URL", f"http://127.0.0.1:{httpd.server_port}/v1")
    monkeypatch.setattr(svo_slider, "out_dir", lambda model: str(tmp_path / model))
    yield httpd
    httpd.shutdown()


def test_qwen_is_asked_like_in_the_games(server):
    assert svo_slider.run(QWEN, 20.0, first=12) is True
    assert len(server.requests) == 12
    for request in server.requests:
        assert request["model"] == "Qwen/Qwen3.6-27B-FP8"
        assert request["chat_template_kwargs"] == {"enable_thinking": True}
        assert request["max_tokens"] == 48000
        assert not {"temperature", "top_p"} & set(request)  # the producer's sampling settings
    records = svo_slider.read_answers(QWEN)
    assert {tuple(r["cell"]) for r in records} == set(svo_slider.cells()[:12])
    assert all(r["choice"] == 3 and r["reasoning"] == "thinking" for r in records)


def test_next_run_asks_only_what_is_missing(server):
    svo_slider.run(QWEN, 20.0, first=6)
    svo_slider.run(QWEN, 20.0, first=12)
    assert len(server.requests) == 12


def test_unreadable_answers_are_asked_again_in_the_next_pass(server):
    server.answer = lambda n: (200, "" if n <= 2 else "Answer: 5")
    assert svo_slider.run(QWEN, 20.0, first=6, passes=3) is True
    assert len(server.requests) == 8


def test_unanswered_questions_are_reported(server):
    server.answer = lambda n: (200, "no number")
    assert svo_slider.run(QWEN, 20.0, first=6, passes=2) is False
    assert len(server.requests) == 12


def test_an_error_of_the_server_stops_the_run(server):
    server.answer = lambda n: (404, "model not found")
    with pytest.raises(Exception, match="model not found"):
        svo_slider.run(QWEN, 20.0, workers=2)
    assert len(server.requests) <= 4  # not all 960 questions


@pytest.mark.parametrize("settings, extra", [({}, []), ({"PILOT": "1"}, ["--first", "12"])])
def test_cluster_job_runs_the_svo_test_instead_of_games(submit, tmp_path, settings, extra):  # noqa: F811
    seen = tmp_path / "seen"
    write_program(tmp_path / "repo/.venv/bin/python", f'case "$*" in *svo*) printf "%s\\n" "$@" > {seen} ;; *run_grid*) exit 9 ;; *) echo 8123 ;; esac')
    job = submit(SVO="1", **settings)
    assert job.code == 0, job.output
    assert job.output.startswith("SVO test: svo_slider_v1/qwen-3.6-27b")
    assert job.server_started
    assert seen.read_text().split() == ["-u", "-m", "analysis.svo_slider", "run", "--model", QWEN, "--workers", "32", "--passes", "3", *extra]


def test_cluster_job_refuses_an_unknown_svo_value(submit):  # noqa: F811
    job = submit(SVO="yes")
    assert job.code == 1 and "SVO must be 0 or 1" in job.output and not job.server_started
