"""Download the five evaluated models from Hugging Face into models/.

Llama-3.1 and Gemma-2 are gated: accept their licenses on Hugging Face and run
`huggingface-cli login` first.
"""

import json
import os

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(ROOT, "configs", "experiment.json")) as f:
    models = json.load(f)["models"]

for m in models:
    local_dir = os.path.join(ROOT, m["path"])
    print(f"Downloading {m['hf_repo']} -> {local_dir}")
    snapshot_download(repo_id=m["hf_repo"], local_dir=local_dir,
                      ignore_patterns=["*.gguf", "*.bin", "original/*"])
print("All models downloaded.")
