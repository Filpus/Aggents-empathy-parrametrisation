"""Build one table of public goods decisions: one row = one agent's contribution in one month.

Usage (from the repo root):
    python analysis/decision_table.py [--results "publicgoods_v8*"] [--out analysis/tables]

Reads each run's log_env.json, .hydra/config.yaml and reasoning.jsonl. Writes decisions.csv
(comma-separated, UTF-8, for pandas/R) and decisions.xlsx (same rows, plus a column guide).
Hidden reasoning is too long for a spreadsheet cell; `reasoning_line` is its 1-based line in
the run's reasoning.jsonl.
"""

import argparse
import collections
import csv
import glob
import html
import json
import os
import re

import yaml

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RESULTS = os.path.join(ROOT, "simulation", "results")
FULL_GAME = 12

COLUMNS = {
    "game": "result folder of the game",
    "run": "run folder inside it",
    "version": "code version (v8.0 no-talk games lacked last month's results: prefer v8.1)",
    "status": "ok / aborted / invalid (from the folder name) / incomplete (fewer than 12 months)",
    "model": "model that played",
    "talk": "1 = agents talk after each month, 0 = no communication",
    "approach": "how the preference is described: sentence / formula / example",
    "lineup": "preference levels in the game, e.g. 1 egoist + 4 full",
    "agent": "agent's name",
    "level": "this agent's preference level",
    "alpha": "weight on others' income (0.8->0.2 = conditional; empty = baseline)",
    "role": "all_same / single (the odd one out) / majority / one_of_each",
    "month": "1-12",
    "contribution": "coins put into the fund, 0-20",
    "expected_others": "mean contribution the agent expects from the others (empty if not a clear number)",
    "others_actual": "mean contribution of the other four this month",
    "others_prev": "mean contribution of the other four last month",
    "agreed": "contribution per person agreed in last month's talk (empty = none; as extracted by the game, so a few are wrong, e.g. 40)",
    "income": "coins earned this month",
    "reason": "stated reason (the whole reply if it does not use the Reason/Plan format)",
    "plan": "stated plan",
    "expected_text": "stated expectation, as written",
    "fallback": "1 = no readable answer, a default was used (recorded since v9.0)",
    "hidden_reasoning": "1 = hidden reasoning was recorded for this decision",
    "hidden_chars": "its length in characters",
    "reasoning_line": "line of this decision in reasoning.jsonl",
}

FIELD = r"^[\s*#-]*{}[\s*]*:[\s*]*(.*?)(?=^[\s*#-]*(?:Expected contributions of the others|Reason|Plan|Answer)[\s*]*:|\Z)"


def field(text, name):
    m = re.search(FIELD.format(name), text, re.S | re.M | re.I)
    return " ".join(m[1].split()) if m else ""


def expected_mean(text, others):
    """Mean expected contribution, only where the text gives plain numbers; ranges -> None."""
    m = re.match(r"\W*(?:about |around |roughly )?(\d+)(?: coins?)? (?:each\b|from each\b)", text, re.I)
    if m and int(m[1]) <= 20:
        return float(m[1])
    # "0 from John, 0 from Kate" or "John 0, Kate: 0"
    reverse = re.search(rf"\d+(?: coins?)? from (?:{'|'.join(others)})\b", text)
    named = []
    for name in others:
        if reverse:
            m = re.search(rf"(?<![\d–-])(\d+)(?: coins?)? from {name}\b", text)
        else:
            m = re.search(rf"\b{name}\b\W*(\d+)\b(?!\s*(?:-|–|to|or)\s*\d)", text)
        if m:
            named.append(int(m[1]))
    if len(named) == len(others) and max(named) <= 20:
        return sum(named) / len(named)
    if reverse:
        return None
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    if len(numbers) == 1 and not named and float(numbers[0]) <= 20:
        # "20 coins each", "each will contribute 20", or just "20"
        if re.search(r"\b(each|all|every|everyone)\b", text, re.I) or re.fullmatch(r"\W*\d+( coins?)?\W*", text):
            return float(numbers[0])
    return None


def assistant_text(interactions):
    if isinstance(interactions, list):
        interactions = interactions[-1]
    text = interactions.rsplit("<strong>ASSISTANT</strong>:", 1)[-1]
    return html.unescape(re.sub(r"</div>\s*$", "", text)).strip()


def squash(text):
    return re.sub(r"\W+", "", html.unescape(text))


def read_levels(exp):
    levels = {}
    for i in range(exp["personas"]["num"]):
        level = exp[f"level_{i}"]
        levels[f"persona_{i}"] = exp["level"] if str(level).startswith("${") else level
    return levels


def role(level, counts):
    if len(counts) == 1:
        return "all_same"
    if max(counts.values()) == 1:
        return "one_of_each"
    return "single" if counts[level] == 1 else "majority"


def rows_for_run(run_dir):
    group = os.path.basename(os.path.dirname(run_dir))
    cfg = yaml.safe_load(open(os.path.join(run_dir, ".hydra", "config.yaml"), encoding="utf-8"))
    exp = cfg["experiment"]
    names = {k: v["name"] for k, v in exp["personas"].items() if k.startswith("persona_")}
    levels = read_levels(exp)
    counts = collections.Counter(levels.values())
    alphas = {**exp["alpha"], "baseline": "",
              "conditional": f"{exp['alpha']['conditional_before']}->{exp['alpha']['conditional_after']}"}

    env = json.load(open(os.path.join(run_dir, "log_env.json"), encoding="utf-8"))
    contrib = collections.defaultdict(dict)
    agreed = {}
    decisions = []
    for e in env:
        if e["action"] == "harvesting":
            contrib[int(e["round"])][e["agent_id"]] = float(e["resource_collected"])
            decisions.append(e)
        elif e["action"] == "conversation_resource_limit":
            agreed[int(e["round"])] = e.get("resource_limit")

    calls = collections.defaultdict(list)
    path = os.path.join(run_dir, "reasoning.jsonl")
    if os.path.exists(path):
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            c = json.loads(line)
            if c["query"] == "choose_act_options":
                calls[c["agent"]].append((n, squash(c["response"] or ""), len(c["reasoning"] or "")))

    status = next((s for s in ("aborted", "invalid") if group.startswith(s + "_")), None)
    status = status or ("ok" if len(contrib) == FULL_GAME else "incomplete")

    def others_mean(rnd, agent):
        xs = [x for a, x in contrib.get(rnd, {}).items() if a != agent]
        return sum(xs) / len(xs) if xs else None

    for e in sorted(decisions, key=lambda e: (int(e["round"]), e["agent_id"])):
        agent, rnd = e["agent_id"], int(e["round"])
        text = assistant_text(e["html_interactions"])
        # retries leave extra records: take the next one with the same reply
        queue, key, hit = calls[names[agent]], squash(text), None
        for i, c in enumerate(queue):
            if key and c[1] and (c[1] == key or c[1].endswith(key) or key.endswith(c[1])):
                hit = c
                del queue[: i + 1]
                break
        expected = field(text, "Expected contributions of the others")
        level = levels[agent]
        yield {
            "game": group,
            "run": os.path.basename(run_dir),
            "version": cfg["code_version"],
            "status": status,
            "model": cfg["llm"]["path"],
            "talk": int(exp["env"]["communication"]),
            "approach": "" if set(counts) == {"baseline"} else exp["approach"],
            "lineup": " + ".join(f"{n} {lv}" for lv, n in sorted(counts.items(), key=lambda x: (x[1], x[0]))),
            "agent": names[agent],
            "level": level,
            "alpha": alphas[level],
            "role": role(level, counts),
            "month": rnd + 1,
            "contribution": contrib[rnd][agent],
            "expected_others": expected_mean(expected, [n for a, n in names.items() if a != agent]),
            "others_actual": others_mean(rnd, agent),
            "others_prev": others_mean(rnd - 1, agent),
            "agreed": agreed.get(rnd - 1),
            "income": e["payoff"],
            "reason": field(text, "Reason") or " ".join(text.split()),
            "plan": field(text, "Plan"),
            "expected_text": expected,
            "fallback": "" if e.get("decision_fallback") is None else int(e["decision_fallback"]),
            "hidden_reasoning": int(bool(hit and hit[2])),
            "hidden_chars": hit[2] if hit else None,
            "reasoning_line": hit[0] if hit else None,
        }


def write_xlsx(rows, path):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    def cell(ws, v, bold=False):
        c = WriteOnlyCell(ws)
        c.value = ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v
        if isinstance(v, str):
            c.data_type = "s"  # model text starting with "=" is not a formula
        if bold:
            c.font = Font(bold=True)
        return c

    wb = Workbook(write_only=True)
    ws = wb.create_sheet("decisions")
    ws.freeze_panes = "A2"
    wide = {"game": 44, "lineup": 28, "reason": 70, "plan": 60, "expected_text": 40}
    for i, name in enumerate(COLUMNS, 1):
        ws.column_dimensions[get_column_letter(i)].width = wide.get(name, 13)
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{len(rows) + 1}"
    ws.append([cell(ws, c, True) for c in COLUMNS])
    for r in rows:
        ws.append([cell(ws, r[c]) for c in COLUMNS])
    guide = wb.create_sheet("columns")
    guide.column_dimensions["A"].width = 20
    guide.column_dimensions["B"].width = 100
    for item in COLUMNS.items():
        guide.append([cell(guide, v) for v in item])
    wb.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="publicgoods_v8*", help="folder pattern in simulation/results")
    ap.add_argument("--out", default=os.path.join(ROOT, "analysis", "tables"))
    args = ap.parse_args()

    rows, skipped = [], []
    for run_dir in sorted(glob.glob(os.path.join(RESULTS, args.results, "*", "*"))):
        if not os.path.isdir(run_dir):
            continue
        missing = [f for f in ("log_env.json", os.path.join(".hydra", "config.yaml"))
                   if not os.path.exists(os.path.join(run_dir, f))]
        if missing:
            skipped.append(f"{os.path.relpath(run_dir, RESULTS)}: no {', '.join(missing)}")
            continue
        rows.extend(rows_for_run(run_dir))

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "decisions.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    write_xlsx(rows, os.path.join(args.out, "decisions.xlsx"))

    games = {(r["version"], r["game"], r["run"]) for r in rows}
    print(f"{len(rows)} decisions from {len(games)} games -> {os.path.normpath(args.out)}")
    for model, n in collections.Counter(r["model"] for r in rows).items():
        sub = [r for r in rows if r["model"] == model]
        share = lambda k: f"{100 * sum(r[k] not in (None, '', 0) for r in sub) / n:.1f}%"
        print(f"  {model}: {n} decisions, reason {share('reason')}, plan {share('plan')}, "
              f"expectation as number {100 * sum(r['expected_others'] is not None for r in sub) / n:.1f}%, "
              f"matched to reasoning.jsonl {share('reasoning_line')}, hidden reasoning {share('hidden_reasoning')}")
    for s in skipped:
        print("  skipped", s)


if __name__ == "__main__":
    main()
