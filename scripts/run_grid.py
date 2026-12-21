"""Run the public goods research grid (any OS: Windows, Linux, macOS).

Every game runs `python -m simulation.main` with thinking switched on in every phase.
Games that already have a complete run (all months in log_env.json) are skipped, so the
script can simply be started again after an interruption (a game has no resume: an
interrupted game is played again from month 1).

Examples (from the repository root):
    python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --dry-run
    python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --games 1-16 --variants talk
    python scripts/run_grid.py --model claude-opus-5-5=opus --model gpt-6-astra=astra60 --games 1 --variants talk
    python scripts/run_grid.py --model ollama-qwen3.5:27b=qwen27b --status
    python scripts/run_grid.py --model vllm-Qwen/Qwen3.6-27B-FP8=qwen27b --concurrent 10   # needs VLLM_BASE_URL

--model PATH[=LABEL]: llm.path as in the config (ollama-<tag> or vllm-<name> for local models) and a short
label used in the result group name g<NN>_<slug>_<talk|nocom>_<LABEL>.
Results: simulation/results/publicgoods_<code version>/<group>/<run>/.
Logs: one file per game in --log-dir (default: logs/grid in the repository).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
DEFAULT_GRID = REPO / "scripts" / "grids" / "publicgoods_levels.yaml"
RESULTS = REPO / "simulation" / "results"
DEFAULT_CODE_VERSION = "v9.0"


@dataclass
class Game:
    number: int
    slug: str
    variant: str  # talk | nocom
    model: str  # llm.path
    label: str
    overrides: list[str] = field(default_factory=list)

    @property
    def group(self) -> str:
        return f"g{self.number:02d}_{self.slug}_{self.variant}_{self.label}"


def parse_numbers(text: str | None, available: list[int]) -> list[int]:
    """'1-3,7' -> [1, 2, 3, 7]; None or 'all' -> every game of the grid."""
    if text is None or text.strip().lower() == "all":
        return sorted(available)
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    missing = sorted(out - set(available))
    if missing:
        raise ValueError(f"games not in the grid: {missing}")
    return sorted(out)


def parse_model(spec: str) -> tuple[str, str]:
    """'ollama-qwen3.5:27b=qwen27b' -> (path, label); without '=' the label comes from the path."""
    path, sep, label = spec.partition("=")
    path = path.strip()
    if not path:
        raise ValueError(f"empty model in {spec!r}")
    if not sep:
        label = path.removeprefix("ollama-")
    label = re.sub(r"[^A-Za-z0-9_.-]+", "", label)
    if not label:
        raise ValueError(f"empty label in {spec!r}")
    return path, label


def load_grid(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        grid = yaml.safe_load(f)
    for key in ("experiment", "variants", "games"):
        if key not in grid:
            raise ValueError(f"{path}: missing '{key}'")
    return grid


def plan_games(grid: dict, models: list[tuple[str, str]], numbers: list[int], variants: list[str]) -> list[Game]:
    games = []
    for path, label in models:
        for variant in variants:
            if variant not in grid["variants"]:
                raise ValueError(f"unknown variant {variant!r}")
            for n in numbers:
                g = grid["games"][n]
                games.append(
                    Game(
                        number=n,
                        slug=g["slug"],
                        variant=variant,
                        model=path,
                        label=label,
                        overrides=[f"experiment={grid['experiment']}", *g["overrides"], *grid["variants"][variant]],
                    )
                )
    return games


def build_command(game: Game, *, python: str, months: int, code_version: str, extra: list[str]) -> list[str]:
    return [
        python,
        "-m",
        "simulation.main",
        *game.overrides,
        f"llm.path={game.model}",
        "llm.is_api=true",
        "llm.thinking=enabled",  # every game reasons in every phase (team decision 2026-12-21)
        # every model plays with the sampling settings of its producer (team decision 2026-12-21)
        "llm.temperature=null",
        "llm.top_p=null",
        f"experiment.env.max_num_rounds={months}",
        f"code_version={code_version}",
        "debug=true",  # no wandb upload; results stay on disk
        f"group_name={game.group}",
        *extra,
    ]


def months_played(log_env: Path) -> int:
    try:
        rows = json.loads(log_env.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    rounds = {str(r.get("round")) for r in rows if r.get("action") == "harvesting"}
    return len(rounds)


def run_dirs(game: Game, code_version: str, results: Path | None = None) -> list[Path]:
    group_dir = (results or RESULTS) / f"publicgoods_{code_version}" / game.group
    if not group_dir.is_dir():
        return []
    return sorted(p for p in group_dir.iterdir() if p.is_dir())


def game_state(game: Game, code_version: str, months: int, results: Path | None = None) -> str:
    """'done' (a run with all months), 'incomplete' (runs, none complete) or 'todo'."""
    dirs = run_dirs(game, code_version, results)
    if any(months_played(d / "log_env.json") >= months for d in dirs):
        return "done"
    return "incomplete" if dirs else "todo"


def child_env(num_ctx: int | None, timeout: float | None, offline: bool) -> dict:
    env = dict(os.environ)
    # thinking in every phase: never let a leftover setting switch it off for Ollama
    env.pop("OLLAMA_NO_THINK_PHASES", None)
    if num_ctx:
        env["OLLAMA_NUM_CTX"] = str(num_ctx)
    if timeout:
        env["OLLAMA_TIMEOUT"] = str(timeout)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def print_status(games: list[Game], code_version: str, months: int) -> dict:
    counts = {"done": 0, "incomplete": 0, "todo": 0}
    for g in games:
        state = game_state(g, code_version, months)
        counts[state] += 1
        print(f"{state:10s} {g.group}")
    print(f"done {counts['done']}, incomplete {counts['incomplete']}, to run {counts['todo']} (of {len(games)})")
    return counts


def run_queue(games: list[Game], args, extra: list[str]) -> int:
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = child_env(args.num_ctx, args.timeout, args.offline)
    queue = [g for g in games if game_state(g, args.code_version, args.months) != "done"]
    skipped = len(games) - len(queue)
    print(f"{len(queue)} games to run, {skipped} already done; {args.concurrent} at a time; logs in {log_dir}")

    # read by .claude/progress.py (live view of the queue)
    (log_dir / "planned.txt").write_text(
        f"months={args.months}\n" + "\n".join(g.group for g in games) + "\n", encoding="utf-8"
    )

    running: list[tuple[Game, subprocess.Popen, object, float]] = []
    failed = 0
    status_file = log_dir / "grid_status.jsonl"

    def stamp():
        return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def finish(game, proc, logf, started):
        nonlocal failed
        logf.close()
        code = proc.returncode
        state = game_state(game, args.code_version, args.months)
        if code != 0 or state != "done":
            failed += 1
        print(f"{stamp()} END   {game.group} exit={code} state={state} ({(time.time() - started) / 3600:.2f} h)")
        with open(status_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"group": game.group, "model": game.model, "exit": code, "state": state,
                                "started": started, "ended": time.time()}) + "\n")

    try:
        while queue or running:
            while queue and len(running) < args.concurrent:
                game = queue.pop(0)
                cmd = build_command(game, python=args.python, months=args.months,
                                    code_version=args.code_version, extra=extra)
                logf = open(log_dir / f"{game.group}.log", "a", encoding="utf-8")
                logf.write(f"\n=== {stamp()} {' '.join(cmd)}\n")
                logf.flush()
                proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=logf, stderr=subprocess.STDOUT)
                running.append((game, proc, logf, time.time()))
                print(f"{stamp()} START {game.group} (pid {proc.pid})")
            time.sleep(2)
            still = []
            for item in running:
                if item[1].poll() is None:
                    still.append(item)
                else:
                    finish(*item)
            running = still
    except KeyboardInterrupt:
        print("Interrupted: stopping the running games (they will be played again on the next start)")
        for game, proc, logf, _ in running:
            if os.name == "nt":
                proc.terminate()
            else:
                proc.send_signal(signal.SIGINT)
        for game, proc, logf, _ in running:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            logf.close()
        return 130
    print(f"{stamp()} QUEUE FINISHED: {failed} game(s) failed or incomplete")
    return 1 if failed else 0


def _stop(signum, frame):
    raise KeyboardInterrupt  # SLURM's SIGTERM before the time limit: same as Ctrl+C


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, help="llm.path[=label]; repeatable")
    p.add_argument("--games", default="all", help="e.g. 1-16,29 (default: all)")
    p.add_argument("--variants", default="talk,nocom", help="talk, nocom or both (default)")
    p.add_argument("--months", type=int, default=12)
    p.add_argument("--code-version", default=DEFAULT_CODE_VERSION)
    p.add_argument("--concurrent", type=int, default=1, help="games at the same time")
    p.add_argument("--num-ctx", type=int, default=None, help="OLLAMA_NUM_CTX for local models")
    p.add_argument("--timeout", type=float, default=None, help="OLLAMA_TIMEOUT in seconds")
    p.add_argument("--offline", action="store_true", help="HF_HUB_OFFLINE=1 (embedding model already downloaded)")
    p.add_argument("--log-dir", default=str(REPO / "logs" / "grid"))
    p.add_argument("--python", default=sys.executable, help="interpreter for the games")
    p.add_argument("--grid", default=str(DEFAULT_GRID))
    p.add_argument("--extra", action="append", default=[], help="extra Hydra override; repeatable")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--status", action="store_true", help="show done / incomplete / to run")
    args = p.parse_args(argv)

    grid = load_grid(Path(args.grid))
    numbers = parse_numbers(args.games, list(grid["games"]))
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    models = [parse_model(m) for m in args.model]
    games = plan_games(grid, models, numbers, variants)
    if any("llm.thinking" in e for e in args.extra):
        p.error("thinking is always enabled; do not override llm.thinking")
    if args.concurrent < 1:
        p.error("--concurrent must be at least 1")

    if args.status:
        print_status(games, args.code_version, args.months)
        return 0
    if args.dry_run:
        for g in games:
            state = game_state(g, args.code_version, args.months)
            cmd = build_command(g, python=args.python, months=args.months,
                                code_version=args.code_version, extra=args.extra)
            print(f"[{state}] {' '.join(cmd)}")
        return 0
    signal.signal(signal.SIGTERM, _stop)
    return run_queue(games, args, args.extra)


if __name__ == "__main__":
    sys.exit(main())
