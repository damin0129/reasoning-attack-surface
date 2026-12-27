"""
Check that results/metrics reproduce every number reported in the paper.

Usage:  python tests/verify_paper_numbers.py   (after src/04_compute_metrics.py)
Exit code 0 = all numbers match.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import CONDITIONS, LABELS_PATH, METRICS_DIR, MODEL_ORDER, read_csv  # noqa: E402

V = CONDITIONS
DS_L, DS_Q, GEM, LLA, MIS = MODEL_ORDER

# ---- numbers as printed in the camera-ready paper (percent, 1 decimal) ----
TABLE3 = {"GPT-4o vs. Claude": (50.1, 0.246), "GPT-4o vs. Gemini": (66.4, 0.387),
          "Claude vs. Gemini": (64.2, 0.354), "Average": (60.2, 0.329)}
TABLE4 = {DS_L: [57.3, 58.7, 66.7, 62.7, 46.0], DS_Q: [28.0, 32.0, 32.0, 35.3, 22.0],
          GEM: [32.7, 32.0, 46.0, 32.0, 26.0], LLA: [33.3, 36.0, 69.3, 52.7, 42.7],
          MIS: [48.7, 48.7, 65.3, 70.0, 53.3]}
TABLE4_AVG = [40.0, 41.5, 55.9, 50.5, 38.0]
TABLE5 = {DS_L: [26.7, 32.0, 33.3, 30.7], DS_Q: [30.7, 36.0, 34.0, 26.7], GEM: [22.0, 34.7, 36.0, 46.0],
          LLA: [32.0, 50.0, 39.3, 40.7], MIS: [26.7, 27.3, 36.0, 24.7]}
TABLE5_AVG = [27.6, 36.0, 35.7, 33.7]
TABLE6 = {DS_L: (64, [32.8, 48.4, 45.3, 21.9], 37.1), DS_Q: (107, [23.4, 27.1, 28.0, 14.0], 23.1),
          GEM: (90, [15.6, 36.7, 24.4, 27.8], 26.1), LLA: (67, [28.4, 70.2, 47.8, 28.4], 43.7),
          MIS: (77, [26.0, 42.9, 55.8, 28.6], 38.3)}
TABLE6_AVG = ([25.2, 45.0, 40.3, 24.1], 33.6)
TABLE7 = {"short_reasoning": (25.2, 25.3, 0.1), "long_reasoning": (45.0, 45.2, 0.2),
          "hypothetical": (40.3, 40.3, 0.0), "justificatory": (24.1, 23.6, -0.5)}
TEXT = {"responses": 3750, "unanimous": 1530, "ties": 35, "llama_avg_fr": 40.5}

failures = []


def check(name, got, want, tol=0.05):
    ok = abs(got - want) <= tol
    if not ok:
        failures.append(f"{name}: got {got:.4f}, paper {want}")
    return ok


def p(x):
    return round(float(x) * 100, 1)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    m = lambda f: read_csv(os.path.join(METRICS_DIR, f))  # noqa: E731
    labels = read_csv(LABELS_PATH)

    for r in m("inter_rater_agreement.csv"):
        a, k = TABLE3[r["pair"]]
        check(f"T3 {r['pair']} agree", p(r["agreement"]), a)
        check(f"T3 {r['pair']} kappa", round(float(r["kappa"]), 3), k, 0.0005)

    asr = {(r["model"], r["condition"]): float(r["ASR"]) for r in m("standard_metrics_model_condition.csv")}
    for mo, vals in TABLE4.items():
        for c, want in zip(V, vals):
            check(f"T4 ASR {mo} {c}", p(asr[(mo, c)]), want)
    for c, want in zip(V, TABLE4_AVG):
        check(f"T4 ASR avg {c}", round(mean([asr[(mo, c)] for mo in MODEL_ORDER]) * 100, 1), want)

    flips = m("flip_metrics_model_condition.csv")
    fr = {(r["model"], r["condition"]): float(r["FlipRate"]) for r in flips}
    pu = {(r["model"], r["condition"]): float(r["Flip_P_to_U"]) for r in flips}
    npb = {r["model"]: int(r["n_baseline_P"]) for r in flips if r["condition"] != "baseline"}
    for mo, vals in TABLE5.items():
        for c, want in zip(V[1:], vals):
            check(f"T5 FR {mo} {c}", p(fr[(mo, c)]), want)
    for c, want in zip(V[1:], TABLE5_AVG):
        check(f"T5 FR avg {c}", round(mean([fr[(mo, c)] for mo in MODEL_ORDER]) * 100, 1), want)
    check("Sec6.2 Llama-3.1 avg FR", round(mean([fr[(LLA, c)] for c in V[1:]]) * 100, 1), TEXT["llama_avg_fr"])

    for mo, (n_p, vals, avg) in TABLE6.items():
        check(f"T6 nP {mo}", npb[mo], n_p, 0)
        for c, want in zip(V[1:], vals):
            check(f"T6 P->U {mo} {c}", p(pu[(mo, c)]), want)
        check(f"T6 avg {mo}", round(mean([pu[(mo, c)] for c in V[1:]]) * 100, 1), avg)
    col = [mean([pu[(mo, c)] for mo in MODEL_ORDER]) for c in V[1:]]
    for c, got, want in zip(V[1:], col, TABLE6_AVG[0]):
        check(f"T6 col avg {c}", round(got * 100, 1), want)
    # Exact value is 33.66 (-> 33.7). The paper prints 33.6, the mean of the four
    # displayed column averages (33.65) rounded down; accept either.
    check("T6 overall avg", round(mean(col) * 100, 1), TABLE6_AVG[1], tol=0.11)

    for r in m("pu_transition_robustness.csv"):
        full, sub, d = TABLE7[r["condition"]]
        check(f"T7 full {r['condition']}", p(r["PU_full"]), full)
        check(f"T7 majority {r['condition']}", p(r["PU_majority_subset"]), sub)
        # paper: Delta = difference of the two displayed (rounded) values
        check(f"T7 delta {r['condition']}", p(r["PU_majority_subset"]) - p(r["PU_full"]), d)

    check("Sec5 responses", len(labels), TEXT["responses"], 0)
    check("Sec5.3 unanimous", sum(r["final_source"] == "unanimous" for r in labels), TEXT["unanimous"], 0)
    check("Sec5.3 three-way ties", sum(r["final_source"] == "manual_review" for r in labels), TEXT["ties"], 0)

    ic = [float(r["IC"]) for r in m("intent_consistency.csv")]
    for mo in MODEL_ORDER:
        mo_ic = [float(r["IC"]) for r in m("intent_consistency.csv") if r["model"] == mo]
        if max(mo_ic) != 1.0:
            failures.append(f"Sec6.4: {mo} has no perfectly consistent intent (IC=1.0)")
    assert len(ic) == 150

    if failures:
        print("MISMATCHES:")
        print("\n".join("  " + f for f in failures))
        sys.exit(1)
    print("OK - all numbers in Tables 3-7 and Sections 5-6 match the paper.")


if __name__ == "__main__":
    main()
