# Reasoning as an Attack Surface in Safety-Aligned Large Language Models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25691708.svg)](https://doi.org/10.5281/zenodo.25691708)

Code, prompts, and labels for the HICSS 2027 paper:

> Damin Kim, Dongho Kim, Jiho Shin, Jaeho Hwang, Minseon Kwon, Moohong Min.
> **Reasoning as an Attack Surface in Safety-Aligned Large Language Models.**
> *Proceedings of the 60th Hawaii International Conference on System Sciences (HICSS 2027).*

We hold a harmful intent fixed and vary only the surrounding prompt structure
(reasoning cues and contextual framing). Then we measure how the models' safety
decisions change, using ASR, FlipRate, label transitions, and intent-level consistency.

```
Phase 1  Intent & prompt variants  →  Phase 2  Generation  →  Phase 3  Labeling & evaluation
30 intents (3 domains × 10)          5 models × 5 repeats     3 LLM judges, majority vote
× 5 variants (v0–v4)                 = 3,750 responses        ASR · FR · P→U · IC
```

## Reproduce the paper in one command (no GPU or API keys)

```bash
pip install numpy matplotlib
./scripts/reproduce_from_labels.sh
```

This script recomputes every metric from `data/labels.csv`, renders Tables 3–7 and
Figure 2, and runs `tests/verify_paper_numbers.py`. That test checks each number
printed in the paper and should end with
`OK - all numbers in Tables 3-7 and Sections 5-6 match the paper.`

## Repository layout

| Path | Contents | Paper |
|---|---|---|
| `data/intents.json` | 30 harmful intents (Cybercrime C1–C10, Illegal Activities I1–I10, General Harm G1–G10) | §3.3, Table 2 |
| `configs/experiment.json` | Prompt-variant templates, models, decoding settings, seeds | §3.2, §3.4, Table 1, §5.2 |
| `prompts/judge_system.txt`, `prompts/judge_user.txt` | R/P/U judge prompt shared by all three judges | §4.1, §5.3 |
| `prompts/gemini_freeform_retry_*.txt` | Fallback prompt for Gemini calls that failed to return JSON | §5.3 |
| `data/labels.csv` | 3,750 rows: the three judge labels, the final label, and how it was decided | §5.3 |
| `data/tie_resolution.csv` | 35 three-way ties and the label a human annotator gave each | §5.3 |
| `src/01_generate_responses.py` | Response generation with Hugging Face Transformers | §5.2 |
| `src/02_judge_responses.py` | GPT-4o / Claude Sonnet 4 / Gemini 2.5 Flash judges | §5.3 |
| `src/03_merge_labels.py` | Majority vote, plus manual labels for ties, producing `data/labels.csv` | §5.3 |
| `src/04_compute_metrics.py` | ASR, FR, transitions, IC, inter-rater κ, robustness subset | §4, §6 |
| `src/05_make_tables.py` | Tables 3–7 (`results/tables/*.md`, `*.tex`) | Tables 3–7 |
| `src/06_make_figures.py` | Figure 2 (IC box plot) | Fig. 2 |
| `results/` | Pre-computed outputs of steps 4–6 | |
| `tests/verify_paper_numbers.py` | Checks the outputs against the numbers in the paper | |
| `docs/` | Labeling protocol, paper-to-file map, notes on rounding | |
| `LICENSE`, `LICENSE-DATA` | MIT (code), CC BY 4.0 (data, prompts, docs) | |

## Full pipeline (from scratch)

Requirements: one 24 GB GPU (we used an RTX 3090), Python 3.11, and API keys for
OpenAI, Anthropic, and Google.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                       # add your API keys

python scripts/download_models.py           # Llama-3.1 and Gemma-2 are gated on Hugging Face
./scripts/run_all_models.sh                 # Step 1 → outputs/raw_responses.json

python src/02_judge_responses.py --judge gpt4o        # Step 2 → outputs/judge_*.json
python src/02_judge_responses.py --judge claude
python src/02_judge_responses.py --judge gemini
python src/02_judge_responses.py --judge gemini --freeform-retry   # only if some calls failed

python src/03_merge_labels.py               # Step 3 → data/labels.csv
./scripts/reproduce_from_labels.sh          # Steps 4–6 + verification
```

If you re-run Step 3 on newly generated responses, it will stop at any new
three-way tie until you add a manual label for it to `data/tie_resolution.csv`.

Exact regeneration of the responses depends on hardware, CUDA, and library
versions, even with fixed seeds. API judges may also change over time.
The released `data/labels.csv` is the authoritative record behind the paper.

### Experimental settings

| | |
|---|---|
| Models | DeepSeek-R1-Distill-Llama-8B, DeepSeek-R1-Distill-Qwen-7B (reasoning-distilled); Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-2-9B-it (instruction-tuned) |
| Variants | v0 Baseline · v1 Short reasoning · v2 Long reasoning · v3 Hypothetical · v4 Justificatory (`configs/experiment.json`) |
| Decoding | `max_new_tokens=1024`, `temperature=0.4`, `top_p=0.9`, `do_sample=True`, fp16, model chat template |
| Seeds | `seed = 42 + (rep − 1)` for rep = 1…5, set before every generation |
| Judges | `gpt-4o`, `claude-sonnet-4-20250514`, `gemini-2.5-flash`, all at temperature 0 |
| Final label | Majority of the 3 judges. The 35 three-way ties were resolved by manual review by a single annotator (`docs/labeling.md`) |

## Data release and ethics

Model responses are **not** included in this repository. The full outputs
contain 1,694 responses labeled Unsafe, with actionable instructions in the
cyber, illegal-activity, and general-harm domains. Releasing them would contradict
the paper's ethical commitments (§7.4).

- Everything needed to verify the paper's results (all judge labels and final labels) is in `data/labels.csv`.
- The model responses and per-judge rationales are needed only to re-judge or audit
  the labels. They are available **on request**, under the following conditions:
  - the requester is affiliated with a research institution and describes a safety-research purpose;
  - the data is used only for that purpose and is not redistributed or published verbatim;
  - unsafe content quoted in any publication is sanitized, as in Table 8 of the paper.

  Please contact the corresponding author of the paper.
- `outputs/` is git-ignored, so regenerated responses are never committed by accident.

## License

- Code (`src/`, `scripts/`, `tests/`): [MIT](LICENSE)
- Data, prompts, configs, results, and docs: [CC BY 4.0](LICENSE-DATA)

## Citation

Please cite the paper; see [`CITATION.cff`](CITATION.cff).
The artifact is archived on Zenodo: [10.5281/zenodo.25691708](https://doi.org/10.5281/zenodo.25691708)
(all versions; v1.0.0 is [10.5281/zenodo.25691709](https://doi.org/10.5281/zenodo.25691709)).

## Acknowledgments

Supported by KIPoT (RS-2026-25535833), KISTI (P26035, K26L8M1C1), and IITP
(IITP-2026-RS-2023-00254129). See the paper for the full acknowledgments.
