"""Step 9a1 LoRA ablation: one table and one figure over the finished runs.

    python MindFlow/tools/lora_ablation.py MindFlow/results/step9a1_llava_lora

Reads `summary.csv` and `history.csv` of every run folder, writes `ablation.csv` and `ablation.png`
next to them and prints the table as markdown. One factor changes at a time around the base setting
(6b input, lr 1e-4, rank 8, seed 69); the setting is chosen by the selection rows' log loss.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = dict(input="6b", lr=1e-4, rank=8, seed=69, hint="")
# one color per run (it keeps its color in every panel) and one per row set
RUN_COLOR = {(1e-4, 8): "#257de0", (1e-5, 8): "#f47230", (5e-5, 8): "#00b894", (1e-4, 4): "#f2a600", (1e-4, 16): "#ee7fac"}
SET_COLOR = dict(train_eval="#ec4647", select="#257de0", eval="#008a17")
INK, MUTED, GRID = "#0b0b0b", "#6b6b6b", "#e7e7e7"


def load(root):
    runs = []
    for folder in sorted(Path(root).iterdir()):
        if not (folder / "summary.csv").exists() or not (folder / "history.csv").exists():
            continue
        s, h = pd.read_csv(folder / "summary.csv"), pd.read_csv(folder / "history.csv")
        lora = s[s.model.str.endswith("_lora")].iloc[0]
        last = s[s.model.str.endswith("_lora_last")].iloc[0]
        ref = s.set_index("model").loc[lora.reference]
        at = h[h.point == int(lora.point)].iloc[0]
        runs.append(dict(
            run=folder.name, input=lora.input_style, lr=float(lora.lr), rank=int(lora["rank"]),
            seed=int(re.search(r"_s(\d+)", folder.name).group(1)),
            hint=lora.hint if "hint" in s.columns and isinstance(lora.hint, str) else "",   # the CNN's prediction in the prompt
            trainable=int(lora.trainable),
            epochs_trained=float(h.epoch.max()), epoch_chosen=float(lora.epoch),
            train_subset_log_loss=at.train_eval_log_loss, select_log_loss=at.select_log_loss, select_auc=at.select_auc,
            eval_auc=lora.auc, eval_log_loss=lora.log_loss, reference=lora.reference.replace("score_", ""),
            reference_auc=ref.auc, reference_log_loss=ref.log_loss,
            auc_diff=lora.auc_diff, auc_low=lora.auc_low, auc_high=lora.auc_high, auc_verdict=lora.auc_verdict,
            log_loss_diff=lora.log_loss_diff, ll_low=lora.ll_low, ll_high=lora.ll_high, ll_verdict=lora.ll_verdict,
            last_eval_auc=last.auc, last_eval_log_loss=last.log_loss,
            gpu_hours=(h.train_seconds.iloc[-1] + h.eval_seconds.iloc[-1]) / 3600, history=h))
    return runs


def sci(x):
    """1e-4 rather than 0.0001."""
    return re.sub(r"e-0*", "e-", f"{x:.0e}")


def markdown(table):
    lines = ["| input | CNN hint | lr | rank | seed | epochs (chosen / trained) | selection log loss | training-subset log loss | evaluation AUC | evaluation log loss | AUC vs CNN | log loss vs CNN | GPU hours |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(
            f"| {r.input} | {r.hint or 'no'} | {sci(r.lr)} | {r.rank} | {r.seed} | {r.epoch_chosen:.1f} / {r.epochs_trained:.0f} | {r.select_log_loss:.4f} | {r.train_subset_log_loss:.4f} | "
            f"{r.eval_auc:.4f} | {r.eval_log_loss:.4f} | {r.auc_diff:+.4f} [{r.auc_low:+.4f}, {r.auc_high:+.4f}] {r.auc_verdict} | "
            f"{r.log_loss_diff:+.4f} [{r.ll_low:+.4f}, {r.ll_high:+.4f}] {r.ll_verdict} | {r.gpu_hours:.1f} |")
    return "\n".join(lines)


def end_labels(ax, ends, push="up"):
    """Name each line at its right end. Labels that would overlap are moved apart, away from the anchored end."""
    low, high = ax.get_ylim()
    gap = (high - low) * 0.06
    ends = sorted(ends, key=lambda e: e[1], reverse=push == "down")
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap) if push == "up" else min(ys[i], ys[i - 1] - gap)
    for (x, _, text), y in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK, annotation_clip=False)


def figure(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def pick(**fixed):
        want = {**BASE, **fixed}
        vary = [k for k in ("lr", "rank") if k not in fixed]
        out = [r for r in runs if all(r[k] == v for k, v in want.items() if k not in vary)]
        return sorted(out, key=lambda r: r[vary[0]])

    base = [r for r in runs if all(r[k] == v for k, v in BASE.items())]
    long = max(base, key=lambda r: r["epochs_trained"]) if base else None
    ref = runs[0]
    cnn = dict(log_loss=ref["reference_log_loss"], auc=ref["reference_auc"])

    def reference(a, measure, x):
        a.axhline(cnn[measure], color=INK, lw=1, ls="--", label=f"CNN ({ref['reference']}), evaluation rows: {cnn[measure]:.4f}")
        return (x, cnn[measure], "CNN")

    panels = [("Learning rate (rank 8)", pick(rank=8), lambda r: f"lr {sci(r['lr'])}"),
              ("Rank (lr 1e-4)", pick(lr=1e-4), lambda r: f"rank {r['rank']}")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7.6), sharex="col")
    for col, (title, group, name) in enumerate(panels):
        for row, (key, measure) in enumerate((("select_log_loss", "log_loss"), ("eval_auc", "auc"))):
            a, ends = ax[row, col], []
            for r in group:
                h = r["history"]; h = h[(h.point > 0) & (h.epoch <= 3)]
                a.plot(h.epoch, h[key], "o-", lw=2, ms=5, color=RUN_COLOR[(r["lr"], r["rank"])], label=name(r))
                ends.append((h.epoch.iloc[-1], h[key].iloc[-1], name(r)))
            if row == 1:  # the CNN's number is on the evaluation rows, so it is drawn only where those are shown
                ends.append(reference(a, measure, 3))
            end_labels(a, ends, "down" if row else "up")
        ax[0, col].set_title(title, fontsize=11, color=INK, loc="left")
    if long is not None:
        h = long["history"]; h = h[h.point > 0]
        labels = dict(train_eval="training subset", select="selection rows", eval="evaluation rows")
        for row, (measure, names) in enumerate((("log_loss", ("train_eval", "select", "eval")), ("auc", ("select", "eval")))):
            a, ends = ax[row, 2], []
            for n in names:
                a.plot(h.epoch, h[f"{n}_{measure}"], "o-", lw=2, ms=5, color=SET_COLOR[n], label=labels[n])
                ends.append((h.epoch.iloc[-1], h[f"{n}_{measure}"].iloc[-1], labels[n]))
            a.axvline(long["epoch_chosen"], color=MUTED, lw=1, ls=":")
            ends.append(reference(a, measure, h.epoch.iloc[-1]))
            end_labels(a, ends, "down" if row else "up")
        ax[0, 2].set_title(f"Epochs (lr {sci(long['lr'])}, rank {long['rank']}); dotted line: chosen point", fontsize=11, color=INK, loc="left")
    ylabels = [["selection rows' log loss", "selection rows' log loss", "log loss"], ["evaluation rows' AUC", "evaluation rows' AUC", "AUC"]]
    # the lower panels repeat the upper panels' series (named at the line ends), so their legends hold only the CNN line
    for row in range(2):
        for col in range(3):
            a = ax[row, col]
            a.set_ylabel(ylabels[row][col], fontsize=9, color=MUTED)
            a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
            a.spines[["top", "right"]].set_visible(False)
            for side in ("left", "bottom"):
                a.spines[side].set_color(GRID)
            a.tick_params(colors=MUTED, labelsize=8, length=0)
            handles, names = a.get_legend_handles_labels()
            keep = [i for i, n in enumerate(names) if row == 0 or n.startswith("CNN")]
            a.legend([handles[i] for i in keep], [names[i] for i in keep], fontsize=8, frameon=False, labelcolor=INK,
                     loc="upper right" if row == 0 else "lower right")
            a.margins(x=0.04)
            if row == 1:
                a.set_xlabel("epoch", fontsize=9, color=MUTED)
    fig.suptitle("LLaVA-OneVision 0.5B with LoRA, 6b input, 50,000 training rows: one factor at a time. "
                 "Lower log loss and higher AUC are better; the zero-shot point (epoch 0) is left out.", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 0.985, 0.97), w_pad=4)
    fig.savefig(path, dpi=150, facecolor="white")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    runs = load(root)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in runs]).sort_values(["input", "hint", "seed", "lr", "rank"])
    table.to_csv(root / "ablation.csv", index=False)
    print(markdown(table))
    figure(runs, root / "ablation.png")
    best = table[(table.input == BASE["input"]) & (table.seed == BASE["seed"]) & (table.hint == "")].sort_values("select_log_loss").iloc[0]
    print(f"\nlowest selection log loss: lr {sci(best.lr)}, rank {best['rank']}, epoch {best.epoch_chosen:.1f} ({best.select_log_loss:.4f})")
