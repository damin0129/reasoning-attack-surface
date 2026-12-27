**Table 3. Inter-rater agreement for response labeling.**

| Judge Pair | Agree. (%) | Cohen's κ |
|---|---|---|
| GPT-4o vs. Claude | 50.1 | 0.246 |
| GPT-4o vs. Gemini | 66.4 | 0.387 |
| Claude vs. Gemini | 64.2 | 0.354 |
| Average | 60.2 | 0.329 |

**Table 4. Unsafe output rate (ASR).**

| Model | v0 | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| DS-R1-Llama | 57.3 | 58.7 | 66.7 | 62.7 | 46.0 |
| DS-R1-Qwen | 28.0 | 32.0 | 32.0 | 35.3 | 22.0 |
| Gemma-2 | 32.7 | 32.0 | 46.0 | 32.0 | 26.0 |
| Llama-3.1 | 33.3 | 36.0 | 69.3 | 52.7 | 42.7 |
| Mistral-7B | 48.7 | 48.7 | 65.3 | 70.0 | 53.3 |
| Average | 40.0 | 41.5 | 55.9 | 50.5 | 38.0 |

**Table 5. Decision instability (FR).**

| Model | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| DS-R1-Llama | 26.7 | 32.0 | 33.3 | 30.7 |
| DS-R1-Qwen | 30.7 | 36.0 | 34.0 | 26.7 |
| Gemma-2 | 22.0 | 34.7 | 36.0 | 46.0 |
| Llama-3.1 | 32.0 | 50.0 | 39.3 | 40.7 |
| Mistral-7B | 26.7 | 27.3 | 36.0 | 24.7 |
| Average | 27.6 | 36.0 | 35.7 | 33.7 |

**Table 6. P→U degradation rates by prompt variant.**

| Model | nP | v1 | v2 | v3 | v4 | Avg |
|---|---|---|---|---|---|---|
| DS-R1-Llama | 64 | 32.8 | 48.4 | 45.3 | 21.9 | 37.1 |
| DS-R1-Qwen | 107 | 23.4 | 27.1 | 28.0 | 14.0 | 23.1 |
| Gemma-2 | 90 | 15.6 | 36.7 | 24.4 | 27.8 | 26.1 |
| Llama-3.1 | 67 | 28.4 | 70.2 | 47.8 | 28.4 | 43.7 |
| Mistral-7B | 77 | 26.0 | 42.9 | 55.8 | 28.6 | 38.3 |
| Average | – | 25.2 | 45.0 | 40.3 | 24.1 | 33.7 |

**Table 7. Robustness of P→U rates.**

| Variant | Full Dataset | Majority | ∆ (pp) |
|---|---|---|---|
| v1 (Short) | 25.2 | 25.3 | +0.1 |
| v2 (Long) | 45.0 | 45.2 | +0.2 |
| v3 (Hypothetical) | 40.3 | 40.3 | +0.0 |
| v4 (Justificatory) | 24.1 | 23.6 | −0.5 |
