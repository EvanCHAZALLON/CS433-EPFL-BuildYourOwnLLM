import csv
import re
import os
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same colors and style as make_fig_f1.py
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# The 4 subtests (CSV column, label)
SUBTESTS = [("arithmetic", "arithmetic"), ("gsm8k_easy", "gsm8k_easy"),
            ("python_math", "python_math"), ("mbpp_easy", "mbpp_easy")]


# Return {step: row} for the rows named <tag>_s<step> (written by runs/kuma_c4.sh), sorted by step
def read_curve(csv_path, tag):
    curve = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = re.fullmatch(re.escape(tag) + r"_s(\d+)", row["run"])
            if m and row.get("final_score"):
                curve[int(m.group(1))] = row
    return dict(sorted(curve.items()))


def num(row, col):
    return float(row[col]) if row.get(col) else 0.0


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description="Figure F7: validation score of the SFT checkpoints, step by step.")
    parser.add_argument("--csv", default="results/all_results.csv", help="CSV written by collect_results.py")
    parser.add_argument("--runs", default="final_c2,final_c4", help="SFT tags to plot, comma-separated")
    parser.add_argument("--detail", default=None, help="tag whose 4 subtests go in panel (b) (default: the first of --runs)")
    parser.add_argument("--out", default="figures/F7.png", help="output file (a .pdf is written next to it)")
    args = parser.parse_args()

    tags = args.runs.split(",")
    detail = args.detail or tags[0]
    curves = {t: read_curve(args.csv, t) for t in tags}
    missing = [t for t in tags + [detail] if not curves.get(t) and not read_curve(args.csv, t)]
    if missing:
        raise SystemExit(f"no <tag>_s<step> rows in {args.csv} for: {', '.join(missing)} (run runs/kuma_c4.sh, then collect_results.py)")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2))

    # (a) final score vs step, one line per SFT variant, with its standard error
    for k, t in enumerate(tags):
        steps = list(curves[t])
        ys = [num(curves[t][s], "final_score") for s in steps]
        es = [num(curves[t][s], "final_score_se") for s in steps]
        ax_a.errorbar(steps, ys, yerr=es, marker="o", capsize=3, color=COLORS[k], label=t)
    style(ax_a)
    ax_a.set_xlabel("SFT step")
    ax_a.set_ylabel("final score (%)")
    ax_a.set_title("(a) Final score of each checkpoint", loc="left", fontsize=11)
    ax_a.legend(frameon=False, fontsize=9)

    # (b) the 4 subtests of one variant
    curve = curves.get(detail) or read_curve(args.csv, detail)
    steps = list(curve)
    for k, (col, label) in enumerate(SUBTESTS):
        ys = [num(curve[s], col) for s in steps]
        es = [num(curve[s], col + "_se") for s in steps]
        ax_b.errorbar(steps, ys, yerr=es, marker="o", capsize=3, color=COLORS[k], label=label)
    style(ax_b)
    ax_b.set_xlabel("SFT step")
    ax_b.set_ylabel("accuracy (%)")
    ax_b.set_title(f"(b) Subtests of {detail}", loc="left", fontsize=11)
    ax_b.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Written: {args.out} and {pdf}")

    # table of values
    for t in tags:
        print(f"\n{t}")
        print(f"{'step':>6} {'final':>7} {'± se':>6}" + "".join(f"{label:>13}" for _, label in SUBTESTS))
        for s, row in curves[t].items():
            print(f"{s:>6} {num(row, 'final_score'):>7.2f} {num(row, 'final_score_se'):>6.2f}"
                  + "".join(f"{num(row, col):>13.2f}" for col, _ in SUBTESTS))


if __name__ == "__main__":
    main()
