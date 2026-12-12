import os
import csv
import argparse

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt

# The groups of bars: (column of the CSV, label on the figure). The final score is drawn last, after a gap.
GROUPS = [
    ("arithmetic", "arithmetic"),
    ("gsm8k_easy", "gsm8k_easy"),
    ("python_math", "python_math"),
    ("mbpp_easy", "mbpp_easy"),
    ("final_score", "Final score"),
]

# Same colors as F1
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_INK, GRID_INK = "#191919", "#e6e6e6"

#Return {run: {col: value}} for the runs in the CSV file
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


def main():
    parser = argparse.ArgumentParser(description="Figure F2: validation scores of each SFT variant, with error bars.")
    parser.add_argument("--csv", default="results/all_results.csv", help="CSV written by collect_results.py")
    parser.add_argument("--runs", required=True, help="comma-separated runs, in the order of the legend")
    parser.add_argument("--labels", default=None, help="comma-separated names shown in the legend (default: the run names)")
    parser.add_argument("--out", default="figures/F2.png", help="output file (a .pdf is written next to it)")
    args = parser.parse_args()

    data = read_scores(args.csv)
    runs = args.runs.split(",")
    labels = args.labels.split(",") if args.labels else runs
    if len(labels) != len(runs):
        raise SystemExit("--labels must have one name per run")
    missing = [r for r in runs if r not in data]
    if missing:
        raise SystemExit(f"no scores in {args.csv} for: {', '.join(missing)}")
    if len(runs) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs per figure (got {len(runs)})")

    centers = [0, 1, 2, 3, 4.4]
    width_total = 0.8
    width = width_total / len(runs)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for k, (run, label) in enumerate(zip(runs, labels)):
        xs = [c - width_total / 2 + (k + 0.5) * width for c in centers]
        ys = [data[run].get(col, 0.0) for col, _ in GROUPS]
        errs = [data[run].get(col + "_se", 0.0) for col, _ in GROUPS]
        ax.bar(xs, ys, width=width * 0.85, color=COLORS[k], label=label, zorder=2,
               yerr=errs, error_kw={"ecolor": "#555555", "elinewidth": 1, "capsize": 2})

    style(ax)
    ax.axvline(3.7, color="#bbbbbb", linewidth=1, linestyle=":")       
    ax.set_xticks(centers)
    ax.set_xticklabels([label for _, label in GROUPS])
    ax.set_ylabel("accuracy (%)", color=TEXT_INK)
    ax.set_title("Validation scores of each SFT variant (error bars: ±1 standard error)",
                 loc="left", color=TEXT_INK, fontsize=11)
    top = max(data[r].get(col, 0) + data[r].get(col + "_se", 0) for r in runs for col, _ in GROUPS)
    ax.set_ylim(0, top * 1.2)
    ax.legend(title="run", ncol=len(runs), frameon=False, loc="upper left", fontsize=9, title_fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Wrote {args.out} and {pdf}")

    # The same numbers as a table, to check the figure and for the report
    print(f"\n{'run':<8}" + "".join(f"{label:>16}" for _, label in GROUPS))
    for run, label in zip(runs, labels):
        cells = "".join(f"{data[run].get(col, float('nan')):>9.1f} ± {data[run].get(col + '_se', 0):<4.1f}" for col, _ in GROUPS)
        print(f"{label:<8}{cells}")


if __name__ == "__main__":
    main()