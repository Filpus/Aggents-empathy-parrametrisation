"""Paper figure: measured SVO angles as a coloured table, one column wide.

Rows = social orientations, columns = models within each prompting method. The number is the mean angle
of the complete tests (5 farmers x 2 option orders), the colour its deviation from the intended angle
(svo_slider.predicted_angles). A model without answers gets empty cells, so Qwen appears by itself once
simulation/results/svo_slider_v1/qwen-3.6-27b/answers.jsonl exists.

Usage:
    python -m analysis.svo_table --out <folder>    # writes fig_svo_angles.tex and fig_svo_angles.pdf
"""

import argparse
import os
import statistics
import subprocess
import tempfile

from analysis import svo_slider

# results folder -> letter, in the order of the other figures of the paper
MODELS = {"deepseek-v4-pro": "D", "gpt-6-astra": "G", "claude-opus-5-5": "C", "qwen-3.6-27b": "Q"}
NAMES = {"D": "DeepSeek V4 Pro", "G": "GPT-6 Astra", "C": "Claude Opus 5.5", "Q": "Qwen3.6 27B"}
METHODS = {"sentence": "Sentence", "formula": "Formula", "example": "Example"}
LEVELS = {
    "egoist": "Individualist",
    "weak": "Weakly prosocial",
    "balance": "Balanced",
    "full": "Altruist",
    "conditional": "Conditional coop.",
}
# all lengths in cm
WIDTH, LABEL_W, CELL, GAP = 8.57, 3.02, 0.44, 0.13
EXACT = 1  # degrees: smaller deviations stay grey

PREAMBLE = r"""% Made by analysis/svo_table.py: change the script, not this file. Text 9pt, as IJCAI requires.
\documentclass[10pt,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{tgtermes}
\usepackage{textcomp}
\usepackage{tikz}
\definecolor{ink}{HTML}{1F1F1F}
\definecolor{soft}{HTML}{6A6A6A}
\definecolor{grid}{HTML}{DEDCD6}
\definecolor{below}{HTML}{BF4A0B}
\definecolor{above}{HTML}{1F5FA8}
\newcommand{\sans}{\fontfamily{qhvc}\upshape\fontsize{9}{9.6}\selectfont}
\begin{document}
\begin{tikzpicture}[x=1cm,y=1cm,
  every node/.style={inner sep=0pt,outer sep=0pt,text=ink,font=\sans,text height=6.4pt,text depth=0pt}]
"""


def degrees(value):
    return str(round(value)).replace("-", r"\textminus ")


def paint(gap):
    if abs(gap) < EXACT:
        return "black!5"
    return f"{'below' if gap < 0 else 'above'}!{min(70, 14 + abs(gap) * 2.7):.0f}"


def cell(x, y, mean, low, high):
    """One table cell with its top left corner at (x, y); mean is None when the model has no answers."""
    box = f"({x + 0.02:.3f},{y - 0.02:.3f}) rectangle ({x + CELL - 0.02:.3f},{y - CELL + 0.02:.3f})"
    middle = f"({x + CELL / 2:.3f},{y - CELL / 2:.3f})"
    if mean is None:
        return [rf"\draw[grid,line width=.6pt] {box};", rf"\node[text=soft] at {middle} {{--}};"]
    gap = mean - min(max(mean, low), high)
    return [rf"\fill[{paint(gap)}] {box};", rf"\node at {middle} {{{degrees(mean)}}};"]


def summaries(model):
    """{(approach, level): (mean, lowest, highest, number of complete tests)}"""
    tests = {}
    for r in svo_slider.read_answers(model):
        if r["choice"] is not None:
            approach, level, farmer, order, item = r["cell"]
            tests.setdefault((approach, level), {}).setdefault((farmer, order), {})[item] = (r["own"], r["other"])
    out = {}
    for condition, by_test in tests.items():
        angles = [svo_slider.svo_angle(*zip(*t.values())) for t in by_test.values() if len(t) == len(svo_slider.ITEMS)]
        if angles:
            out[condition] = (statistics.mean(angles), min(angles), max(angles), len(angles))
    return out


def figure(data):
    """TikZ document for {results folder: summaries}."""
    left = lambda i, j: LABEL_W + i * (len(MODELS) * CELL + GAP) + j * CELL
    out = [r"\node[anchor=base west,text=soft] at (0,-.68) {expected angle};"]
    for i, name in enumerate(METHODS.values()):
        out.append(rf"\node[anchor=base,font=\sans\bfseries] at ({left(i, len(MODELS) / 2):.3f},-.28) {{{name}}};")
        for j, letter in enumerate(MODELS.values()):
            out.append(rf"\node[anchor=base,text=soft] at ({left(i, j) + CELL / 2:.3f},-.68) {{{letter}}};")
    y = -0.78
    for level, label in LEVELS.items():
        low, high = svo_slider.predicted_angles(svo_slider.LEVELS[level][1])
        expected = rf"\textpm {round(high)}" if high - low > 1 else str(round(low))
        out.append(rf"\node[anchor=west] at (0,{y - CELL / 2:.3f}) {{{label}}};")
        out.append(rf"\node[anchor=east,text=soft] at ({LABEL_W - 0.1:.3f},{y - CELL / 2:.3f}) {{{expected}\textdegree}};")
        for i, method in enumerate(METHODS):
            for j, model in enumerate(MODELS):
                mean = data[model].get((method, level), (None,))[0]
                out += cell(left(i, j), y, mean, low, high)
        y -= CELL
    y -= 0.12
    out.append(rf"\node[anchor=west] at (0,{y - CELL / 2:.3f}) {{No orientation}};")
    for j, (model, letter) in enumerate(MODELS.items()):
        x = LABEL_W + j
        mean = data[model].get(("sentence", "baseline"), (None,))[0]
        out.append(rf"\node[anchor=west,text=soft] at ({x + 0.04:.3f},{y - CELL / 2:.3f}) {{{letter}}};")
        out.append(rf"\node[anchor=west] at ({x + 0.32:.3f},{y - CELL / 2:.3f}) {{{'--' if mean is None else degrees(mean)}}};")
    y -= CELL + 0.2
    for k, gap in enumerate((-17, -7, 0, 7, 17)):
        out.append(rf"\fill[{paint(gap)}] ({3.42 + k * 0.36:.2f},{y + 0.12:.3f}) rectangle ({3.76 + k * 0.36:.2f},{y - 0.12:.3f});")
    out.append(rf"\node[anchor=east] at (3.32,{y:.3f}) {{below expected}};")
    out.append(rf"\node[anchor=west] at (5.32,{y:.3f}) {{above expected}};")
    y -= 0.12
    for k, (letter, name) in enumerate(NAMES.items()):
        x, row = (LABEL_W + 0.04, LABEL_W + 3.04)[k % 2], y - 0.4 * (1 + k // 2)
        out.append(rf"\node[anchor=west,text=soft] at ({x:.3f},{row:.3f}) {{{letter}}};")
        out.append(rf"\node[anchor=west] at ({x + 0.32:.3f},{row:.3f}) {{{name}}};")
    out.append(rf"\node[anchor=west] at (0,{y - 0.4:.3f}) {{Models}};")
    y -= 0.8
    out.insert(0, rf"\useasboundingbox (0,0) rectangle ({WIDTH},{y - 0.18:.3f});")
    return PREAMBLE + "\n".join(out) + "\n\\end{tikzpicture}\n\\end{document}\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="folder for fig_svo_angles.tex and fig_svo_angles.pdf")
    a = p.parse_args()
    data = {model: summaries(model) for model in MODELS}
    if not any(data.values()):
        raise SystemExit("no SVO answers found, run `dvc pull` first")
    path = os.path.join(a.out, "fig_svo_angles.tex")
    with open(path, "w") as f:
        f.write(figure(data))
    with tempfile.TemporaryDirectory() as tmp:  # keeps .aux and .log out of the paper folder
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}", path],
                       check=True, stdout=subprocess.DEVNULL)
        with open(os.path.join(tmp, "fig_svo_angles.pdf"), "rb") as src, open(os.path.join(a.out, "fig_svo_angles.pdf"), "wb") as dst:
            dst.write(src.read())
    print(f"written: {path} and fig_svo_angles.pdf, without answers: {[m for m in MODELS if not data[m]]}")


if __name__ == "__main__":
    main()
