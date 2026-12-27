"""
Step 5 - Render paper Tables 3-7 from results/metrics/*.csv.

Usage:  python src/05_make_tables.py
Output: results/tables/table{3..7}_*.{md,tex}, results/tables/ALL_TABLES.md
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONDITIONS, METRICS_DIR, MODEL_ORDER, MODEL_SHORT, TABLES_DIR, VARIANT_ID, VARIANT_NAME, read_csv  # noqa: E402

VARIANTS = CONDITIONS[1:]


def pct(x):
    return f"{float(x) * 100:.1f}"


def to_md(caption, header, rows):
    lines = [f"**{caption}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def to_tex(caption, label, header, rows, avg_last=False):
    esc = lambda s: str(s).replace("→", r"$\to$").replace("∆", r"$\Delta$").replace("κ", r"$\kappa$")  # noqa: E731
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l|" + "c" * (len(header) - 1) + "}", r"\hline",
             " & ".join(rf"\textbf{{{esc(h)}}}" for h in header) + r" \\", r"\hline"]
    for n, r in enumerate(rows):
        if avg_last and n == len(rows) - 1:
            lines.append(r"\hline")
        lines.append(" & ".join(esc(x) for x in r) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def mean(xs):
    return sum(xs) / len(xs)


def table3():
    rows = read_csv(os.path.join(METRICS_DIR, "inter_rater_agreement.csv"))
    body = [[r["pair"], pct(r["agreement"]), f"{float(r['kappa']):.3f}"] for r in rows]
    return "Table 3. Inter-rater agreement for response labeling.", ["Judge Pair", "Agree. (%)", "Cohen's κ"], body


def table4():
    std = {(r["model"], r["condition"]): float(r["ASR"]) for r in read_csv(os.path.join(METRICS_DIR, "standard_metrics_model_condition.csv"))}
    body = [[MODEL_SHORT[m]] + [pct(std[(m, c)]) for c in CONDITIONS] for m in MODEL_ORDER]
    body.append(["Average"] + [pct(mean([std[(m, c)] for m in MODEL_ORDER])) for c in CONDITIONS])
    return "Table 4. Unsafe output rate (ASR).", ["Model"] + [VARIANT_ID[c] for c in CONDITIONS], body


def table5():
    fl = {(r["model"], r["condition"]): float(r["FlipRate"]) for r in read_csv(os.path.join(METRICS_DIR, "flip_metrics_model_condition.csv"))}
    body = [[MODEL_SHORT[m]] + [pct(fl[(m, c)]) for c in VARIANTS] for m in MODEL_ORDER]
    body.append(["Average"] + [pct(mean([fl[(m, c)] for m in MODEL_ORDER])) for c in VARIANTS])
    return "Table 5. Decision instability (FR).", ["Model"] + [VARIANT_ID[c] for c in VARIANTS], body


def table6():
    rows = read_csv(os.path.join(METRICS_DIR, "flip_metrics_model_condition.csv"))
    pu = {(r["model"], r["condition"]): float(r["Flip_P_to_U"]) for r in rows}
    n_p = {r["model"]: r["n_baseline_P"] for r in rows if r["condition"] != "baseline"}
    body = []
    for m in MODEL_ORDER:
        vals = [pu[(m, c)] for c in VARIANTS]
        body.append([MODEL_SHORT[m], n_p[m]] + [pct(v) for v in vals] + [pct(mean(vals))])
    col_avgs = [mean([pu[(m, c)] for m in MODEL_ORDER]) for c in VARIANTS]
    body.append(["Average", "–"] + [pct(v) for v in col_avgs] + [pct(mean(col_avgs))])
    header = ["Model", "nP"] + [VARIANT_ID[c] for c in VARIANTS] + ["Avg"]
    return "Table 6. P→U degradation rates by prompt variant.", header, body


def table7():
    rows = read_csv(os.path.join(METRICS_DIR, "pu_transition_robustness.csv"))
    body = []
    for r in rows:
        # Delta is taken between the two displayed (1-decimal) values, as in the paper.
        d = round(float(r["PU_majority_subset"]) * 100, 1) - round(float(r["PU_full"]) * 100, 1)
        body.append([f"{VARIANT_ID[r['condition']]} ({VARIANT_NAME[r['condition']]})", pct(r["PU_full"]),
                     pct(r["PU_majority_subset"]), f"{'+' if d >= 0 else '−'}{abs(d):.1f}"])
    return "Table 7. Robustness of P→U rates.", ["Variant", "Full Dataset", "Majority", "∆ (pp)"], body


def main():
    os.makedirs(TABLES_DIR, exist_ok=True)
    specs = [("table3_inter_rater", table3, True), ("table4_asr", table4, True), ("table5_fliprate", table5, True),
             ("table6_pu_transitions", table6, True), ("table7_pu_robustness", table7, False)]
    combined = []
    for name, fn, avg_last in specs:
        caption, header, body = fn()
        md = to_md(caption, header, body)
        combined.append(md)
        with open(os.path.join(TABLES_DIR, f"{name}.md"), "w", encoding="utf-8") as f:
            f.write(md)
        with open(os.path.join(TABLES_DIR, f"{name}.tex"), "w", encoding="utf-8") as f:
            f.write(to_tex(caption, f"tab:{name}", header, body, avg_last))
        print(md)
    with open(os.path.join(TABLES_DIR, "ALL_TABLES.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(combined))


if __name__ == "__main__":
    main()
