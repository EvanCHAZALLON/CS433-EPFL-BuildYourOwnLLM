import csv
import matplotlib
matplotlib.use("Agg")          
import matplotlib.pyplot as plt
import os
import argparse

# One color per run, same order as in the CSV file.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# 6 texts
TEXTS = [
    ("bpb_fineweb", "FineWeb"),
    ("bpb_finemath", "FineMath"),
    ("bpb_codeparrot", "CodeParrot"),
    ("bpb_gsm8k", "GSM8K\nsolutions"),
    ("bpb_tinygsm", "TinyGSM\nsolutions"),
    ("bpb_mbpp", "MBPP\nsolutions"),
]


#Return a dict of {run: {text: loss}} from a CSV file 
def read_losses(csv_path):
    
    runs = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            losses = {}
            for col, _ in TEXTS:
                if row.get(col):                 # case non vide
                    losses[col] = float(row[col])
            if losses:                           # on ignore les runs sans loss (ex. smoke, lot C)
                runs[row["run"]] = losses
    return runs


#Variation compare to A0 losses, in percent. Returns a dict of {run: [loss1, loss2, ...]} with the same order as TEXTS. -> Below 0 better than A0
def relative_change(data, ref):
    ref_losses = data[ref]
    changes = {}
    for run, losses in data.items():
        if run == ref:
            continue                                     # la référence vaudrait 0 partout
        values = []
        for col, _ in TEXTS:
            if col in losses and col in ref_losses:
                values.append(100 * (losses[col] - ref_losses[col]) / ref_losses[col])
            else:
                values.append(None)                      # loss manquante pour ce run ou pour la référence
        changes[run] = values
    return changes

#One bar per run, grouped by text.
def grouped_bars(ax, runs, values, width_total=0.8):
    
    width = width_total / len(runs)                       
    for k, run in enumerate(runs):                        
        xs = [i - width_total / 2 + (k + 0.5) * width for i in range(len(TEXTS))]
        ys = [v if v is not None else 0.0 for v in values[run]]
        ax.bar(xs, ys, width=width * 0.85, color=COLORS[k], label=run)
    ax.set_xticks(range(len(TEXTS)))                      
    ax.set_xticklabels([label for _, label in TEXTS])     

def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)                 



def main():
    parser = argparse.ArgumentParser(description="Figure F1 : loss sur les 6 textes fixes selon le mélange.")
    parser.add_argument("--csv", default="results/all_results.csv", help="CSV écrit par collect_results.py")
    parser.add_argument("--runs", default="A0,A1,A2,A3,A4", help="runs à afficher, séparés par des virgules")
    parser.add_argument("--ref", default="A0", help="run de référence du panneau (b)")
    parser.add_argument("--out", default="figures/F1.png", help="fichier de sortie (un .pdf est écrit à côté)")
    args = parser.parse_args()

    data = read_losses(args.csv)
    runs = args.runs.split(",")

    # Vérifications : des messages clairs plutôt qu'une erreur obscure
    missing = [r for r in runs + [args.ref] if r not in data]
    if missing:
        raise SystemExit(f"pas de loss dans {args.csv} pour : {', '.join(missing)}")
    if len(runs) > len(COLORS):
        raise SystemExit(f"{len(COLORS)} runs maximum par figure (reçu {len(runs)})")

    absolute = {r: [data[r].get(col) for col, _ in TEXTS] for r in runs}
    changes = relative_change({r: data[r] for r in runs + [args.ref]}, args.ref)
    changes[args.ref] = [0.0] * len(TEXTS)

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True,
                                     gridspec_kw={"height_ratios": [1, 1.2]})

    # (a) losses
    grouped_bars(ax_a, runs, absolute)
    style(ax_a)
    ax_a.set_ylabel("loss (bits per byte)")
    ax_a.set_title("(a) Loss on each fixed text", loc="left", fontsize=11)
    top = max(v for r in runs for v in absolute[r] if v is not None)
    ax_a.set_ylim(0, top * 1.25)                         
    ax_a.legend(title="run", ncol=len(runs), frameon=False, loc="upper left", fontsize=9, title_fontsize=9)

    # (b) variation compared to reference
    grouped_bars(ax_b, runs, changes)
    style(ax_b)
    ax_b.axhline(0, color="#191919", linewidth=1, zorder=3)
    ax_b.set_ylabel(f"change vs {args.ref} (%)")
    ax_b.set_title(f"(b) Change relative to {args.ref} (below 0 = better than {args.ref})", loc="left", fontsize=11)
    lim = max(abs(v) for r in runs for v in changes[r] if v is not None) * 1.15
    ax_b.set_ylim(-lim, lim)                             

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print(f"Écrit : {args.out} et {pdf}")

    # table of values
    print(f"\n{'run':<8}" + "".join(f"{label.split()[0]:>12}" for _, label in TEXTS))
    for r in runs:
        print(f"{r:<8}" + "".join(f"{v:>12.4f}" if v is not None else f"{'-':>12}" for v in absolute[r]))


if __name__ == "__main__":
    main()