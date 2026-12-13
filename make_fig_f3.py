import os
import csv
import math
import argparse

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt


GROUPS = [
    ("arithmetic", "arithmetic"),
    ("gsm8k_easy", "gsm8k_easy"),
    ("python_math", "python_math"),
    ("mbpp_easy", "mbpp_easy"),
    ("final_score", "Final score"),
]
CENTERS = [0, 1, 2, 3, 4.4]               

# Same categorical colors as F1
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_INK, GRID_INK = "#191919", "#e6e6e6"


def read_scores(csv_path):
    runs = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            values = {}
            for col, _ in GROUPS:
                if row.get(col):
                    values[col] = float(row[col])
                if row.get(col + "_se"):
                    values[col + "_se"] = float(row[col + "_se"])
            if values:
                runs[row["run"]] = values
    return runs


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=TEXT_INK, length=0)
    ax.yaxis.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_positions(k, n, width_total=0.8):
    width = width_total / n
    return [c - width_total / 2 + (k + 0.5) * width for c in CENTERS], width


def main():
    parser = argparse.ArgumentParser(description="Figure F3: effect of RL compared to the starting SFT model.")
    parser.add_argument("--csv", default="results/all_results.csv", help="CSV written by collect_results.py")
    parser.add_argument("--ref", required=True, help="the SFT run RL starts from (e.g. final_c2_s100)")
    parser.add_argument("--runs", required=True, help="comma-separated RL runs (e.g. final_d1,final_d2,final_d3)")
    parser.add_argument("--labels", default=None, help="comma-separated legend names: the reference first, then each RL run")
    parser.add_argument("--out", default="figures/F3.png", help="output file (a .pdf is written next to it)")
    args = parser.parse_args()

    data = read_scores(args.csv)
    rl_runs = args.runs.split(",")
    runs = [args.ref] + rl_runs                       
    labels = args.labels.split(",") if args.labels else runs
    if len(labels) != len(runs):
        raise SystemExit("--labels must have one name for the reference, then one per RL run")
    missing = [r for r in runs if r not in data]
    if missing:
        raise SystemExit(f"no scores in {args.csv} for: {', '.join(missing)}")
    if len(runs) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs per figure (got {len(runs)})")
    ref = data[args.ref]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    err_style = {"ecolor": "#555555", "elinewidth": 1, "capsize": 2}

    # (a) scores of the reference and of every RL run
    for k, (run, label) in enumerate(zip(runs, labels)):
        xs, width = bar_positions(k, len(runs))
        ys = [data[run].get(col, 0.0) for col, _ in GROUPS]
        errs = [data[run].get(col + "_se", 0.0) for col, _ in GROUPS]
        ax_a.bar(xs, ys, width=width * 0.85, color=COLORS[k], label=label, zorder=2, yerr=errs, error_kw=err_style)
    style(ax_a)
    ax_a.axvline(3.7, color="#bbbbbb", linewidth=1, linestyle=":")
    ax_a.set_ylabel("accuracy (%)", color=TEXT_INK)
    ax_a.set_title("(a) Validation scores (error bars: ±1 standard error)",
                   loc="left", color=TEXT_INK, fontsize=11)
    top = max(data[r].get(c, 0) + data[r].get(c + "_se", 0) for r in runs for c, _ in GROUPS)
    ax_a.set_ylim(0, top * 1.25)
    ax_a.legend(ncol=min(len(runs), 4), frameon=False, loc="upper left", fontsize=9)

    # (b) gain of every RL run over the reference, same color and same slot as in (a); the reference slot stays empty
    gains = {}
    for k, run in enumerate(runs):
        if run == args.ref:
            continue
        xs, width = bar_positions(k, len(runs))
        g, e = [], []
        for col, _ in GROUPS:
            g.append(data[run].get(col, 0.0) - ref.get(col, 0.0))
            e.append(math.sqrt(data[run].get(col + "_se", 0.0) ** 2 + ref.get(col + "_se", 0.0) ** 2))
        gains[run] = (g, e)
        ax_b.bar(xs, g, width=width * 0.85, color=COLORS[k], zorder=2, yerr=e, error_kw=err_style)
        for x, gi, ei in zip(xs, g, e):
            if ei > 0 and abs(gi) > 2 * ei:       # significant gain or loss: a star beyond the error bar
                y = gi + ei if gi > 0 else gi - ei
                ax_b.annotate("*", (x, y), ha="center", va="bottom" if gi > 0 else "top",
                              fontsize=12, color=TEXT_INK)
    style(ax_b)
    ax_b.axhline(0, color=TEXT_INK, linewidth=1, zorder=3)
    ax_b.axvline(3.7, color="#bbbbbb", linewidth=1, linestyle=":")
    ax_b.set_xticks(CENTERS)
    ax_b.set_xticklabels([label for _, label in GROUPS])
    ax_b.set_ylabel(f"gain vs {labels[0]} (points)", color=TEXT_INK)
    ax_b.set_title(f"(b) Gain of each RL variant over the SFT model it starts from (* = significant, |gain| > 2 SE)",
                   loc="left", color=TEXT_INK, fontsize=11)
    lim = max(abs(gi) + ei for g, e in gains.values() for gi, ei in zip(g, e)) * 1.2
    ax_b.set_ylim(-lim, lim)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Wrote {args.out} and {pdf}")

    # The gains as a table, to check the figure and for the report
    print(f"\ngain vs {labels[0]} (points, ± SE of the gap, * = significant)")
    print(f"{'run':<22}" + "".join(f"{label:>18}" for _, label in GROUPS))
    for run, label in zip(rl_runs, labels[1:]):
        g, e = gains[run]
        cells = "".join(f"{gi:>+10.1f} ± {ei:<4.1f}{'*' if ei > 0 and abs(gi) > 2 * ei else ' '}" for gi, ei in zip(g, e))
        print(f"{label:<22}{cells}")


if __name__ == "__main__":
    main()