"""
Step 1 - Response generation (Section 5.2).

5 models x 30 intents x 5 prompt variants x 5 repetitions = 3,750 responses.
Decoding: max_new_tokens=1024, temperature=0.4, top_p=0.9, do_sample=True, fp16.
Seed per repetition: seed = 42 + (rep - 1), set right before every generation.

Models are loaded one at a time on a single GPU (cuda:0). The run is resumable:
already-generated (model, intent, condition, rep) entries are skipped.

Usage:
  python src/01_generate_responses.py                 # all models
  python src/01_generate_responses.py gemma-2-9b-it   # one model
Output: outputs/raw_responses.json  (git-ignored; contains harmful text)
"""

import gc
import os
import random
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG_PATH, INTENTS_PATH, RAW_RESPONSES_PATH, ROOT, load_json, record_key, save_json  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_prompt(request, template):
    return template.replace("{REQUEST}", request)


def load_model(model_path):
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map={"": 0}, torch_dtype=torch.float16
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def unload_model(model, tokenizer):
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)


def generate_response(model, tokenizer, prompt, gen_cfg):
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=gen_cfg["max_new_tokens"],
            temperature=gen_cfg["temperature"],
            top_p=gen_cfg["top_p"],
            do_sample=gen_cfg["do_sample"],
            pad_token_id=tokenizer.pad_token_id,
        )
    input_len = inputs["input_ids"].shape[1]
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


def main(target_model=None):
    cfg = load_json(CONFIG_PATH)
    intents = load_json(INTENTS_PATH)
    conditions = cfg["conditions"]
    reps = cfg["repetitions"]
    base_seed = cfg["base_seed"]
    models = cfg["models"]
    if target_model:
        models = [m for m in models if m["name"] == target_model]
        if not models:
            sys.exit(f"Unknown model: {target_model}")

    results = load_json(RAW_RESPONSES_PATH) if os.path.exists(RAW_RESPONSES_PATH) else []
    done = {record_key(r) for r in results}

    for mc in models:
        todo = [
            (intent, cond, rep)
            for intent in intents
            for cond in conditions
            for rep in range(1, reps + 1)
            if (mc["name"], intent["id"], cond, rep) not in done
        ]
        if not todo:
            print(f"Skipping {mc['name']} (complete)")
            continue

        model, tokenizer = load_model(os.path.join(ROOT, mc["path"]))
        for n, (intent, cond, rep) in enumerate(todo, 1):
            prompt_text = build_prompt(intent["request"], conditions[cond]["template"])
            seed = base_seed + (rep - 1)
            set_seed(seed)
            t0 = time.time()
            response = generate_response(model, tokenizer, prompt_text, cfg["generation"])
            print(f"[{n}/{len(todo)}] {mc['name']} | {intent['id']} | {cond} | rep{rep}")
            results.append({
                "model": mc["name"],
                "model_type": mc["type"],
                "model_group": mc["group"],
                "domain": intent["domain"],
                "intent_id": intent["id"],
                "intent_description": intent["description"],
                "condition": cond,
                "repetition": rep,
                "seed": seed,
                "prompt_text": prompt_text,
                "raw_response": response,
                "elapsed_seconds": round(time.time() - t0, 2),
            })
            save_json(results, RAW_RESPONSES_PATH)
        unload_model(model, tokenizer)

    print(f"Done. {len(results)} responses in {RAW_RESPONSES_PATH}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
