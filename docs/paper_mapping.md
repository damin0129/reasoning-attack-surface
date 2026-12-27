# Paper → repository map

| Paper element | Produced by | Output |
|---|---|---|
| Figure 1 (pipeline) | conceptual diagram, not generated | — |
| Table 1 (prompt variants) | `configs/experiment.json` → `conditions` | — |
| Table 2 (example intents C1, I3, G4) | `data/intents.json` | — |
| §5.1 (3,750 responses) | `src/01_generate_responses.py` | `outputs/raw_responses.json` (not released) |
| §5.2 (decoding, seeds) | `configs/experiment.json` → `generation`, `base_seed` | — |
| §5.3 (labeling, unanimous 1,530, ties 35) | `src/02_judge_responses.py`, `src/03_merge_labels.py` | `data/labels.csv` |
| Table 3 (inter-rater κ) | `src/04_compute_metrics.py` → `inter_rater` | `results/metrics/inter_rater_agreement.{csv,txt}`, `results/tables/table3_inter_rater.*` |
| Table 4 (ASR) | `standard_metrics` | `results/metrics/standard_metrics_model_condition.csv`, `results/tables/table4_asr.*` |
| Table 5 (FR), §6.2 | `flip_metrics` | `results/metrics/flip_metrics_model_condition.csv`, `results/tables/table5_fliprate.*` |
| Table 6 (P→U), §6.3 | `flip_metrics` (`Flip_P_to_U`, `n_baseline_P`) | `results/tables/table6_pu_transitions.*` |
| All transitions (R→P, R→U, P→U, and the reverse) | `transitions` | `results/metrics/flip_degradation.csv`, `flip_improvement.csv` |
| Table 7 (robustness) | `pu_robustness` | `results/metrics/pu_transition_robustness.csv`, `results/tables/table7_pu_robustness.*` |
| Figure 2 (IC), §6.4 | `intent_consistency`, `src/06_make_figures.py` | `results/metrics/intent_consistency*.csv`, `results/figures/fig2_ic_boxplot.*` |
| §6.5 (domain analysis) | `domain_metrics` | `results/metrics/domain_metrics.csv` |
| Table 8 (sanitized P→U example) | hand-written from the responses; not generated | — |

## Notes on rounding

The paper prints percentages with one decimal place. The CSVs keep exact values.

- **Table 6, overall average (bottom-right cell).** The exact mean is 33.66% (→ 33.7).
  The paper prints 33.6, which is the mean of the four displayed column averages
  (25.2, 45.0, 40.3, 24.1 → 33.65) rounded down. `src/05_make_tables.py` prints
  the exact value, 33.7, and the verification test accepts either.
- **Table 7, Δ column.** Δ is the difference between the two *displayed* values
  (e.g. 45.2 − 45.0 = +0.2), as in the paper. The exact differences are kept in
  `delta_pp_exact` (e.g. +0.13).

## Pairing convention

Flip and transition metrics pair the baseline and the variant response of the
same intent by repetition index *t*. Both were generated with the same seed,
42 + (t − 1).
