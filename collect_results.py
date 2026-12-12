import os
import re
import csv
import json
import glob
import math
import argparse

# 4 subsets
SUBSETS = ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]

# Each family is a list of subsets. The final score is the average of the two families.
FAMILIES = {"math": ["math/arithmetic", "math/gsm8k_easy"],
            "code": ["code/python_math", "code/mbpp_easy"]}

# 6 texts, need to be change if different names are used in results files.
BPB_SOURCES = ["fineweb", "finemath", "codeparrot", "gsm8k", "tinygsm", "mbpp"]

# Order of coluns in CSV File
COLUMNS = (
    ["run", "model"]
    + ["bpb_" + s for s in BPB_SOURCES]
    + ["arithmetic", "arithmetic_se", "gsm8k_easy", "gsm8k_easy_se",
       "python_math", "python_math_se", "mbpp_easy", "mbpp_easy_se"]
    + ["math", "math_se", "code", "code_se", "final_score", "final_score_se"]
)


#Loss with 4 decimals, other scores with 2 decimals
def fmt(key, value):
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4f}" if key.startswith("bpb_") else f"{value:.2f}"
    return value

#Standart error of a precision p (between 0 and 1)
def standard_error(p, n):
    if n <= 0:
        return float("nan")
    return math.sqrt(p * (1 - p) / n)

#Combine standard errors of several independent tests (between 0 and 1)
def combine_se(*ses):
    return math.sqrt(sum(s ** 2 for s in ses)) / len(ses)

#read a results/<run>.json file written by eval.py. Returns a dict of {column: value} for the CSV.
def read_scores(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = data["summary"]

    row = {"model": data["model"]}
    se = {}                                   
    for name in SUBSETS:
        s = summary["subsets"].get(name)
        if s is None:
            continue
        p, n = s["accuracy"], s["n"]
        se[name] = standard_error(p, n)
        short = name.split("/")[1]
        row[short] = 100 * p
        row[short + "_se"] = 100 * se[name]
        row[short + "_n"] = n

    
    family_se = {}
    for family, subsets in FAMILIES.items():
        if family not in summary["families"]:
            continue
        row[family] = 100 * summary["families"][family]
        if all(s in se for s in subsets):     
            family_se[family] = combine_se(*(se[s] for s in subsets))
            row[family + "_se"] = 100 * family_se[family]

    # Final score : ½ math + ½ code
    row["final_score"] = 100 * summary["final_score"]
    if len(family_se) == 2:
        row["final_score_se"] = 100 * combine_se(family_se["math"], family_se["code"])
    return row

# Read a results/<run>_bpb.json file written by eval.py. Returns a dict of {column: value} for the CSV (loss -> bpb).
# Depends on how results are written
def read_bpb(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    values = data.get("bpb", data.get("loss", data))   
    row = {}
    for source, value in values.items():
        if isinstance(value, (int, float)):         
            row["bpb_" + source] = value
    return row

#Read all results/*.json and results/*_bpb.json files, return a dict of {run: {column: value}} for the CSV.
def collect(results_dir):
    runs = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        name = os.path.basename(path)[:-len(".json")]      
        is_bpb = name.endswith("_bpb")
        run = name[:-len("_bpb")] if is_bpb else name       
        try:
            values = read_bpb(path) if is_bpb else read_scores(path)
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            print(f"ignored : {path} (not a recognized result file : {type(e).__name__} {e})")
            continue
        runs.setdefault(run, {"run": run}).update(values)  
    return runs


#Sort key of dict
def run_sort_key(run):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", run)]


#Functions to print results in a spreadsheet-friendly format
def print_for_sheet(runs, run_names, what="bpb"):
    if what == "bpb":
        cols, digits = ["bpb_" + s for s in BPB_SOURCES], 4
    else:
        cols, digits = [s.split("/")[1] for s in SUBSETS], 1
    for run in run_names:
        row = runs.get(run, {})
        cells = ["" if row.get(c) is None else f"{row[c]:.{digits}f}".replace(".", ",") for c in cols]
        print("\t".join(cells))


#Compare run to the best run, print a summary of the differences and whether they are significant or not (2 SE threshold)
def print_comparison(runs, run_names):
    rows = [(r, runs[r]) for r in run_names if "final_score" in runs.get(r, {})]
    if not rows:
        print("None of these runs have a final score.")
        return
    rows.sort(key=lambda x: x[1]["final_score"], reverse=True)
    best, b = rows[0]
    print(f"{'run':<10}{'final':>8}{'± SE':>7}{'math':>7}{'code':>7}   vs {best}")
    for run, r in rows:
        line = f"{run:<10}{r['final_score']:>8.2f}{r.get('final_score_se', 0):>7.2f}{r['math']:>7.2f}{r['code']:>7.2f}"
        if run != best:
            diff = r["final_score"] - b["final_score"]
            se = math.sqrt(b.get("final_score_se", 0) ** 2 + r.get("final_score_se", 0) ** 2)
            verdict = "significant" if abs(diff) > 2 * se else "not significant (equivalent)"
            line += f"   {diff:+.2f} ± {se:.2f} -> {verdict}"
        print(line)



#Main function : parse args, collect results, write CSV
def main():
    parser = argparse.ArgumentParser(description="Gather results/*.json into one CSV, one run per line.")
    parser.add_argument("--results-dir", default="results", help="directory with <run>.json and <run>_bpb.json")
    parser.add_argument("--out", default=None, help="output CSV (default: <results-dir>/all_results.csv)")
    parser.add_argument("--sheet", default=None, help="comma-separated runs (e.g. A0,A1): print values ready to paste into the tracking sheet")
    parser.add_argument("--what", default="bpb", choices=["bpb", "scores"], help="with --sheet: losses (columns O-T) or scores (columns U-X)")
    parser.add_argument("--compare", default=None, help="comma-separated runs (e.g. C0,C1,C2): ranking and significance of the gaps")
    args = parser.parse_args()
    out = args.out or os.path.join(args.results_dir, "all_results.csv")

    runs = collect(args.results_dir)
    if args.sheet:
        print_for_sheet(runs, args.sheet.split(","), args.what)
        return
    if args.compare:
        print_comparison(runs, args.compare.split(","))
        return
    if not runs:
        print(f"No result files found in {args.results_dir}/")
        return

    extra = sorted({k for row in runs.values() for k in row} - set(COLUMNS))
    columns = COLUMNS + extra

    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="")
        writer.writeheader()
        for run in sorted(runs, key=run_sort_key):
            writer.writerow({k: fmt(k, v) for k, v in runs[run].items()})
    print(f"{len(runs)} run(s) written to {out}")


if __name__ == "__main__":
    main()