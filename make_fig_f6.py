import os
import csv
import argparse

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt

TOTAL_COLOR = "#257de0"                   # totals: baseline and final model
GAIN_COLOR = "#00b894"                    # a step that raises the score
LOSS_COLOR = "#f47230"                    # a step that lowers it 
TEXT_INK, GRID_INK = "#191919", "#e6e6e6"


def read_final_scores(csv_path):
    scores = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("final_score"):
                scores[row["run"]] = float(row["final_score"])
    return scores


def main():
    parser = argparse.ArgumentParser(description="Figure F6: cascade from the baseline to the final model.")
    parser.add_argument("--csv", default="results/all_results.csv", help="CSV written by collect_results.py")
    parser.add_argument("--baseline", type=float, default=8.87, help="final score of the course baseline")
    parser.add_argument("--steps", required=True,
                        help='semicolon-separated "label:run" pairs, in the order of the recipe; '
                             'each run is the model obtained after that step')
    parser.add_argument("--out", default="figures/F6.png", help="output file (a .pdf is written next to it)")
    args = parser.parse_args()

    scores = read_final_scores(args.csv)
    steps = [s.rsplit(":", 1) for s in args.steps.split(";")]     
    missing = [run for _, run in steps if run not in scores]
    if missing:
        raise SystemExit(f"no final score in {args.csv} for: {', '.join(missing)}")

    # The bars: first total, one floating bar per step, last total
    labels = ["Baseline"] + [label for label, _ in steps] + ["Final model"]
    previous = args.baseline
    bottoms, heights, colors, texts = [0.0], [args.baseline], [TOTAL_COLOR], [f"{args.baseline:.2f}"]
    for label, run in steps:
        gain = scores[run] - previous
        bottoms.append(min(previous, scores[run]))           
        heights.append(abs(gain))
        colors.append(GAIN_COLOR if gain >= 0 else LOSS_COLOR)
        texts.append(f"{gain:+.2f}")
        previous = scores[run]
    bottoms.append(0.0)
    heights.append(previous)
    colors.append(TOTAL_COLOR)
    texts.append(f"{previous:.2f}")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = range(len(labels))
    ax.bar(xs, heights, bottom=bottoms, width=0.6, color=colors, zorder=2)

    # Dotted connectors: the level reached after each bar, carried to the next one
    levels = [args.baseline] + [scores[run] for _, run in steps]
    for i, level in enumerate(levels):
        ax.plot([i + 0.3, i + 0.7], [level, level], color="#999999", linewidth=1, linestyle=":", zorder=1)

    # The value of each bar, just above it
    for x, b, h, text in zip(xs, bottoms, heights, texts):
        ax.annotate(text, (x, b + h), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, color=TEXT_INK)

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=TEXT_INK, length=0)
    ax.yaxis.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([l.replace(" (", "\n(") for l in labels])          
    ax.set_ylabel("final score (validation suite)", color=TEXT_INK)
    ax.set_title("From the baseline to the final model", loc="left", color=TEXT_INK, fontsize=11)
    ax.set_ylim(0, max(b + h for b, h in zip(bottoms, heights)) * 1.15)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Wrote {args.out} and {pdf}\n")
    for label, text in zip(labels, texts):
        print(f"  {label:<34} {text}")


if __name__ == "__main__":
    main()