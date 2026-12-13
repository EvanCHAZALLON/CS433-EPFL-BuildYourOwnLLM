import os
import re
import argparse

import matplotlib
matplotlib.use("Agg")                     
import matplotlib.pyplot as plt

TRAIN_RE = re.compile(r"^step (\d+)/(\d+) .*?\| loss: ([0-9.]+)")
VAL_RE = re.compile(r"^Step (\d+) \| Validation bpb: ([0-9.]+)")
TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
TEXT_INK, GRID_INK = "#191919", "#e6e6e6"


def read_log(path):
    train, val, total = [], [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            m = TRAIN_RE.match(line)
            if m:
                train.append((int(m.group(1)), float(m.group(3))))
                total = int(m.group(2))
                continue
            m = VAL_RE.match(line)
            if m:
                val.append((int(m.group(1)), float(m.group(2))))
    return train, val, total


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=TEXT_INK, length=0)
    ax.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description="Figure F8: loss curves of the final pretraining run.")
    parser.add_argument("--log", required=True, help="text log printed by scripts.base_train")
    parser.add_argument("--skip", type=int, default=20,
                        help="leave out the first N steps of the training loss (very high at the start, they flatten the curve)")
    parser.add_argument("--out", default="figures/F8.png", help="output file (a .pdf is written next to it)")
    args = parser.parse_args()

    train, val, total = read_log(args.log)
    if not train and not val:
        raise SystemExit(f"no 'step ... | loss:' or 'Validation bpb' line found in {args.log}: is it the base_train log?")
    if total and train and train[-1][0] < total - 1:
        print(f"warning: the log stops at step {train[-1][0]} of {total}: the run did not finish, or the log is cut")

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)

    # (a) training loss
    pts = [(s, v) for s, v in train if s >= args.skip]
    if pts:
        ax_a.plot([s for s, _ in pts], [v for _, v in pts], color=TRAIN_COLOR, linewidth=1.2)
        s_end, v_end = pts[-1]
        ax_a.annotate(f"{v_end:.3f}", (s_end, v_end), xytext=(4, 0), textcoords="offset points",
                      va="center", fontsize=9, color=TEXT_INK)
    style(ax_a)
    ax_a.set_ylabel("training loss (nats/token)", color=TEXT_INK)
    ax_a.set_title(f"(a) Training loss (smoothed, printed at every step; first {args.skip} steps left out)",
                   loc="left", color=TEXT_INK, fontsize=11)

    # (b) validation bpb
    if val:
        ax_b.plot([s for s, _ in val], [v for _, v in val], color=VAL_COLOR, linewidth=2,
                  marker="o", markersize=5)
        s_end, v_end = val[-1]
        ax_b.annotate(f"{v_end:.4f}", (s_end, v_end), xytext=(4, 0), textcoords="offset points",
                      va="center", fontsize=9, color=TEXT_INK)
    style(ax_b)
    ax_b.set_xlabel("training step", color=TEXT_INK)
    ax_b.set_ylabel("validation bpb", color=TEXT_INK)
    ax_b.set_title("(b) Validation loss (bits per byte, held-out data of the mixture, every 250 steps)",
                   loc="left", color=TEXT_INK, fontsize=11)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Wrote {args.out} and {pdf}")
    print(f"{len(train)} training points (last step {train[-1][0] if train else '-'} of {total}), "
          f"{len(val)} validation points")
    if val:
        print(f"validation bpb: {val[0][1]:.4f} at step {val[0][0]} -> {val[-1][1]:.4f} at step {val[-1][0]}")


if __name__ == "__main__":
    main()