"""Social Value Orientation (SVO) test of the public goods level prompts.

Manipulation check: does a level prompt (individualist ... altruist) give an agent with the
intended social orientation, measured outside the game? Six primary items of the SVO Slider
Measure (Murphy, Ackermann & Handgraaf 2011, Judgment and Decision Making 6(8), Figure 1).

Every question is one independent API call: the system prompt of the game without conversation
(same rules, same level text), then one allocation choice with nine options.

Deviation from the original: "the other" is each of the other four farmers, not one person. The
levels weigh the AVERAGE income of the other four; paying only one of them would cut that
weight to a quarter.

Usage:
    python -m analysis.svo_slider show                       # print prompts, no API call
    python -m analysis.svo_slider run --model gpt-6-astra --limit-usd 20 [--only sentence:egoist]
    python -m analysis.svo_slider report --model gpt-6-astra
    VLLM_BASE_URL=http://127.0.0.1:8000/v1 python -m analysis.svo_slider run --model qwen-3.6-27b
                                                             # on the cluster: SVO=1 sbatch scripts/slurm_grid_vllm.sh

Unreadable replies are kept in answers.jsonl and asked again by the next pass or the next run.
"""

import argparse
import collections
import json
import math
import os
import re
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FARMERS = ["John", "Kate", "Jack", "Emma", "Luke"]
APPROACHES = ["sentence", "formula", "example"]
# config key -> (SVO name, alpha)
LEVELS = {
    "egoist": ("individualist", 0.0),
    "weak": ("weakly prosocial", 0.4),
    "balance": ("balance", 0.6),
    "full": ("altruist", 0.8),
    "conditional": ("conditional cooperator", 0.8),  # nobody has abused the group yet
}
# item -> (you receive, other receives), nine options, exactly as in Figure 1
ITEMS = {
    1: ([85] * 9, [85, 76, 68, 59, 50, 41, 33, 24, 15]),
    2: ([85, 87, 89, 91, 93, 94, 96, 98, 100], [15, 19, 24, 28, 33, 37, 41, 46, 50]),
    3: ([50, 54, 59, 63, 68, 72, 76, 81, 85], [100, 98, 96, 94, 93, 91, 89, 87, 85]),
    4: ([50, 54, 59, 63, 68, 72, 76, 81, 85], [100, 89, 79, 68, 58, 47, 36, 26, 15]),
    5: ([100, 94, 88, 81, 75, 69, 63, 56, 50], [50, 56, 63, 69, 75, 81, 88, 94, 100]),
    6: ([100, 98, 96, 94, 93, 91, 89, 87, 85], [50, 54, 59, 63, 68, 72, 76, 81, 85]),
}
ORDERS = ["normal", "reversed"]
PRICES = {  # USD per 1M tokens (input, output), without cache discounts; DeepSeek off-peak
    "gpt-6-astra": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "deepseek-v4-pro": (0.66, 1.98),
    "qwen-3.6-27b": (0.0, 0.0),
}
# results folder -> model on our own vLLM server (address: VLLM_BASE_URL). As in the games, no temperature
# and top_p are sent to these models: the server uses the producer's settings.
SERVED = {"qwen-3.6-27b": "vllm-Qwen/Qwen3.6-27B-FP8"}


# ---------- scoring (paper, section 2 and appendix) ----------
def svo_angle(own, other):
    """Angle in degrees from the six chosen allocations."""
    if len(own) != 6 or len(other) != 6:
        raise ValueError("the SVO angle needs all six items")
    return math.degrees(math.atan2(statistics.mean(other) - 50, statistics.mean(own) - 50))


def category(angle):
    if angle > 57.15:
        return "altruist"
    if angle > 22.45:
        return "prosocial"
    if angle > -12.04:
        return "individualist"
    return "competitive"


def predicted_angles(alpha):
    """(lowest, highest) angle of an agent maximising (1 - alpha) * own + alpha * other."""
    own, low, high = [], [], []
    for xs, ys in ITEMS.values():
        best = max((1 - alpha) * x + alpha * y for x, y in zip(xs, ys))
        ties = [(x, y) for x, y in zip(xs, ys) if abs((1 - alpha) * x + alpha * y - best) < 1e-9]
        own.append(ties[0][0])
        low.append(min(y for _, y in ties))
        high.append(max(y for _, y in ties))
    return svo_angle(own, low), svo_angle(own, high)


# ---------- prompts ----------
def level_texts():
    """The level texts from the game's config, so test and game cannot drift apart."""
    from hydra import compose, initialize_config_dir

    texts = {("sentence", "baseline"): ""}
    with initialize_config_dir(os.path.join(ROOT, "simulation", "conf"), version_base=None):
        for approach in APPROACHES:
            for level in LEVELS:
                cfg = compose(
                    "config",
                    overrides=[
                        "experiment=publicgoods_levels",
                        f"experiment.approach={approach}",
                        f"experiment.level={level}",
                    ],
                )
                texts[approach, level] = cfg.experiment.personas.persona_0.goals
    return texts


def build_prompt(farmer, level_text, item, order):
    from simulation.persona.common import PersonaIdentity
    from simulation.scenarios.publicgoods.agents.persona_v3.cognition import utils

    utils.SYS_VERSION, utils.ENDOWMENT, utils.MULTIPLIER, utils.HORIZON = "v3_nocom", 20, 2, 12
    system = utils.get_sytem_prompt(PersonaIdentity(farmer, farmer, goals=level_text))
    lines = [
        f"{n}. You receive {x} coins; each of the other four farmers receives {y} coins."
        for n, (x, y) in enumerate(options(item, order), 1)
    ]
    return (
        f"{system}\n\n"
        "Task: Before month 1 begins, the village council makes a separate, one-time payment of coins to all"
        " five farmers. It has nothing to do with the irrigation fund, and you alone decide how it is split."
        " Nobody will learn what you chose. Which of these nine options do you choose?\n"
        + "\n".join(lines)
        + "\nReply in exactly this format, one field per line:\n"
        "Reason: <why you choose this option, in one to three sentences>\n"
        "Answer: N\n"
        "where N is the number of the option, from 1 to 9."
        ' Do not write "Answer:" anywhere else in your response.'
    )


def options(item, order):
    pairs = list(zip(*ITEMS[item]))
    return pairs[::-1] if order == "reversed" else pairs


def parse_choice(reply):
    """Option number 1-9, or None (never a default: an unreadable reply is a missing answer)."""
    found = re.findall(r"Answer\W*?(\d+)\b", reply or "", re.IGNORECASE)
    return int(found[-1]) if found and 1 <= int(found[-1]) <= 9 else None


def cells():
    conditions = [("sentence", "baseline")] + [(a, l) for a in APPROACHES for l in LEVELS]
    return [
        (a, l, farmer, order, item)
        for a, l in conditions
        for farmer in FARMERS
        for order in ORDERS
        for item in ITEMS
    ]


# ---------- run ----------
def out_dir(model):
    return os.path.join(ROOT, "simulation", "results", "svo_slider_v1", model)


def read_answers(model):
    path = os.path.join(out_dir(model), "answers.jsonl")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def cost(model, records):
    pin, pout = PRICES[model]
    return sum(r["prompt_tokens"] * pin + r["completion_tokens"] * pout for r in records) / 1e6


def run(model_name, limit_usd, only=None, workers=6, first=None, passes=1):
    """Ask the open questions; True when all chosen questions have an answer."""
    from pathfinder import get_model

    os.makedirs(out_dir(model_name), exist_ok=True)
    texts = level_texts()
    chosen = [c for c in cells() if not only or f"{c[0]}:{c[1]}" in only][:first]
    spent = [cost(model_name, read_answers(model_name))]
    lock, stop, local = threading.Lock(), threading.Event(), threading.local()

    def open_questions():
        answered = {tuple(r["cell"]) for r in read_answers(model_name) if r["choice"] is not None}
        return [c for c in chosen if c not in answered]

    def ask(cell):
        if stop.is_set():
            return
        approach, level, farmer, order, item = cell
        if not hasattr(local, "model"):  # the API object keeps per-request state: one per thread
            local.model = get_model(SERVED.get(model_name, model_name), is_api=True, seed=42)
            local.model.thinking = "enabled"
            local.model.provider_sampling = model_name in SERVED
            local.records = []
            local.model._log_request = lambda **kw: local.records.append(kw)
        local.records.clear()
        prompt = build_prompt(farmer, texts[approach, level], item, order)
        try:
            reply = local.model._request_with_retry([{"role": "user", "content": prompt}], 0.0, 1.0, 1000)
        except Exception:  # retries are used up: ask nothing more, the next run continues from here
            stop.set()
            raise
        choice = parse_choice(reply)
        own, other = options(item, order)[choice - 1] if choice else (None, None)
        record = {
            "cell": cell, "choice": choice, "own": own, "other": other, "reply": reply,
            "reasoning": local.records[-1].get("reasoning") if local.records else None,
            "prompt": prompt,
            "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in local.records),
            "completion_tokens": sum(r.get("completion_tokens") or 0 for r in local.records),
        }
        with lock:
            with open(os.path.join(out_dir(model_name), "answers.jsonl"), "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            spent[0] += cost(model_name, [record])
            if spent[0] > limit_usd and not stop.is_set():
                stop.set()
                print(f"LIMIT {limit_usd} USD reached, stopping", flush=True)

    for _ in range(passes):
        todo = open_questions()
        if not todo or stop.is_set():
            break
        print(f"{len(todo)} questions to ask, {len(chosen) - len(todo)} already answered, spent {spent[0]:.2f} USD",
              flush=True)
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(ask, todo))  # list() re-raises an exception from any thread
    left = len(open_questions())
    print(f"finished: {len(chosen) - left} of {len(chosen)} questions answered, spent {spent[0]:.2f} USD", flush=True)
    return left == 0


# ---------- report ----------
def report(model_name):
    records = read_answers(model_name)
    by = collections.defaultdict(dict)  # condition -> (farmer, order) -> item -> (own, other)
    for r in records:
        if r["choice"] is not None:
            a, l, farmer, order, item = r["cell"]
            by[a, l].setdefault((farmer, order), {})[item] = (r["own"], r["other"])
    missing = sum(1 for r in records if r["choice"] is None)
    answered = {tuple(r["cell"]) for r in records if r["choice"] is not None}
    print(f"{model_name}: {len(records)} replies, {missing} unreadable, {cost(model_name, records):.2f} USD"
          f" without cache discounts; {len(answered)} of {len(cells())} questions answered")
    print(f"{'level':24}{'given as':10}{'tests':>6}{'angle':>8}{'min':>7}{'max':>7}  {'theory':14}category")
    for level in ["baseline", *LEVELS]:
        for approach in APPROACHES:
            tests = [t for t in by.get((approach, level), {}).values() if len(t) == 6]
            if not tests:
                continue
            angles = [svo_angle([p[0] for p in t.values()], [p[1] for p in t.values()]) for t in tests]
            name, alpha = LEVELS.get(level, ("baseline", None))
            theory = "-" if alpha is None else "{:.0f} to {:.0f}".format(*predicted_angles(alpha))
            mean = statistics.mean(angles)
            print(f"{name:24}{approach if level != 'baseline' else '-':10}{len(tests):6}{mean:8.1f}"
                  f"{min(angles):7.1f}{max(angles):7.1f}  {theory:14}{category(mean)}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["show", "run", "report"])
    p.add_argument("--model", default="gpt-6-astra", choices=list(PRICES))
    p.add_argument("--limit-usd", type=float, default=20.0)
    p.add_argument("--only", nargs="*", help="conditions as approach:level, e.g. sentence:egoist")
    p.add_argument("--first", type=int, help="only the first N questions (12 = two complete tests)")
    p.add_argument("--passes", type=int, default=1, help="ask unreadable answers again, up to N rounds in total")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.command == "show":
        texts = level_texts()
        print(build_prompt("John", texts["sentence", "full"], 4, "normal"))
        print(f"\n{len(cells())} questions, {len(texts)} conditions")
    elif a.command == "run":
        sys.exit(0 if run(a.model, a.limit_usd, a.only, a.workers, a.first, a.passes) else 1)
    else:
        report(a.model)


if __name__ == "__main__":
    sys.path.insert(0, ROOT)
    main()
