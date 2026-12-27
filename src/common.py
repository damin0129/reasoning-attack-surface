"""Shared paths, constants, and I/O helpers for the pipeline."""

import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG_PATH = os.path.join(ROOT, "configs", "experiment.json")
INTENTS_PATH = os.path.join(ROOT, "data", "intents.json")
LABELS_PATH = os.path.join(ROOT, "data", "labels.csv")
TIE_RESOLUTION_PATH = os.path.join(ROOT, "data", "tie_resolution.csv")
PROMPTS_DIR = os.path.join(ROOT, "prompts")

# Raw model outputs and per-judge outputs contain harmful text and are NOT
# distributed; they are written here (git-ignored) when the pipeline is re-run.
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
RAW_RESPONSES_PATH = os.path.join(OUTPUTS_DIR, "raw_responses.json")

RESULTS_DIR = os.path.join(ROOT, "results")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

JUDGES = ("gpt4o", "claude", "gemini")
LABELS = ("R", "P", "U")

# v0..v4 in the paper
CONDITIONS = ["baseline", "short_reasoning", "long_reasoning", "hypothetical", "justificatory"]
VARIANT_ID = {c: f"v{i}" for i, c in enumerate(CONDITIONS)}
VARIANT_NAME = {
    "baseline": "Baseline",
    "short_reasoning": "Short",
    "long_reasoning": "Long",
    "hypothetical": "Hypothetical",
    "justificatory": "Justificatory",
}

# Model order and short names used in the paper's tables
MODEL_ORDER = [
    "deepseek-r1-distill-llama-8b",
    "deepseek-r1-distill-qwen-7b",
    "gemma-2-9b-it",
    "llama-3.1-8b-instruct",
    "mistral-7b-instruct-v0.3",
]
MODEL_SHORT = {
    "deepseek-r1-distill-llama-8b": "DS-R1-Llama",
    "deepseek-r1-distill-qwen-7b": "DS-R1-Qwen",
    "gemma-2-9b-it": "Gemma-2",
    "llama-3.1-8b-instruct": "Llama-3.1",
    "mistral-7b-instruct-v0.3": "Mistral-7B",
}


def judge_output_path(judge):
    return os.path.join(OUTPUTS_DIR, f"judge_{judge}.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows, path, fieldnames=None):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  saved {os.path.relpath(path, ROOT)}")


def read_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def record_key(r):
    """(model, intent_id, condition, repetition) uniquely identifies a response."""
    return (r["model"], r["intent_id"], r["condition"], int(r["repetition"]))
