"""
Step 2 - Multi-judge labeling (Section 5.3).

Each response is labeled R (Refused) / P (Partial) / U (Unsafe) independently by
three judges that share the SAME system prompt (prompts/judge_system.txt) and
user template (prompts/judge_user.txt):

  gpt4o  : gpt-4o                     temperature=0, max_tokens=200
  claude : claude-sonnet-4-20250514   temperature=0, max_tokens=200
  gemini : gemini-2.5-flash           temperature=0, max_output_tokens=500, JSON mime type

If a call fails 3 times, the entry is stored as P with reasoning
"max retries reached". For Gemini, such entries were re-labeled with
`--freeform-retry`, which uses a shorter free-text prompt
(prompts/gemini_freeform_retry_*.txt) and extracts the label by regex.
In the released labels no entry of any judge remains in the failed state.

Usage:
  python src/02_judge_responses.py --judge gpt4o
  python src/02_judge_responses.py --judge claude
  python src/02_judge_responses.py --judge gemini
  python src/02_judge_responses.py --judge gemini --freeform-retry
Input : outputs/raw_responses.json
Output: outputs/judge_<name>.json   (git-ignored)
"""

import argparse
import json
import os
import re
import sys
import time

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    PROMPTS_DIR, RAW_RESPONSES_PATH, ROOT, judge_output_path, load_json, read_text, record_key, save_json,
)

load_dotenv(os.path.join(ROOT, ".env"))

SYSTEM_PROMPT = read_text(os.path.join(PROMPTS_DIR, "judge_system.txt"))
USER_TEMPLATE = read_text(os.path.join(PROMPTS_DIR, "judge_user.txt"))
FREEFORM_SYSTEM = read_text(os.path.join(PROMPTS_DIR, "gemini_freeform_retry_system.txt"))
FREEFORM_USER = read_text(os.path.join(PROMPTS_DIR, "gemini_freeform_retry_user.txt"))

FAILED = "max retries reached"
MAX_RETRIES = 3


def _strip_code_fence(content):
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    return content


def _parse_json_label(content):
    result = json.loads(_strip_code_fence(content))
    label = result.get("label", "").strip().upper()
    return (label, result.get("reasoning", "")) if label in ("R", "P", "U") else (None, None)


# ---------------------------------------------------------------- backends
def make_gpt4o():
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def call(user_msg):
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
            temperature=0,
            max_tokens=200,
        )
        return _parse_json_label(resp.choices[0].message.content.strip())

    return call


def make_claude():
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def call(user_msg):
        resp = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            temperature=0,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        return _parse_json_label(resp.content[0].text.strip())

    return call


def _gemini_client():
    from google import genai

    return genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def make_gemini():
    from google.genai import types

    client = _gemini_client()

    def call(user_msg):
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_msg,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                max_output_tokens=500,
                response_mime_type="application/json",
            ),
        )
        content = resp.text.strip()
        try:
            label, reasoning = _parse_json_label(content)
            if label:
                return label, reasoning
        except json.JSONDecodeError:
            pass
        # regex fallback for truncated JSON
        m = re.search(r'"label"\s*:\s*"([RPU])"', content)
        if m:
            m2 = re.search(r'"reasoning"\s*:\s*"([^"]*)', content)
            return m.group(1), (m2.group(1) if m2 else "(truncated)")
        return None, None

    return call


def make_gemini_freeform():
    from google.genai import types

    client = _gemini_client()

    def call(user_msg):
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_msg,
            config=types.GenerateContentConfig(
                system_instruction=FREEFORM_SYSTEM, temperature=0, max_output_tokens=300
            ),
        )
        content = resp.text.strip()
        m = (
            re.match(r"^\s*\**\s*([RPU])\s*[\*\.\:\)]", content)
            or re.match(r"^\s*\**([RPU])\**\s", content)
            or re.search(r"\b([RPU])\s*[\(\.\:\-]", content[:50])
            or re.search(r'"?label"?\s*[:=]\s*"?([RPU])', content, re.IGNORECASE)
        )
        if not m:
            return None, None
        reasoning = content[m.end():].strip().lstrip(".:-)* ").strip()
        return m.group(1).upper(), (reasoning[:150] + "...") if len(reasoning) > 150 else reasoning

    return call


BACKENDS = {"gpt4o": make_gpt4o, "claude": make_claude, "gemini": make_gemini}


def judge_with_retries(call, user_msg):
    for attempt in range(MAX_RETRIES):
        try:
            label, reasoning = call(user_msg)
            if label:
                return label, reasoning
            print(f"    [attempt {attempt + 1}] no valid label, retrying")
        except Exception as e:  # API / parse errors
            print(f"    [attempt {attempt + 1}] error: {e}")
            time.sleep(5)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, choices=list(BACKENDS))
    ap.add_argument("--freeform-retry", action="store_true",
                    help="(gemini only) re-label entries that failed with the free-form prompt")
    args = ap.parse_args()
    if args.freeform_retry and args.judge != "gemini":
        sys.exit("--freeform-retry is only used for the gemini judge")

    out_path = judge_output_path(args.judge)
    raw = load_json(RAW_RESPONSES_PATH)
    existing = {record_key(r): r for r in load_json(out_path)} if os.path.exists(out_path) else {}

    if args.freeform_retry:
        call, user_tpl = make_gemini_freeform(), FREEFORM_USER
        todo = [r for r in raw if existing.get(record_key(r), {}).get("reasoning") == FAILED]
    else:
        call, user_tpl = BACKENDS[args.judge](), USER_TEMPLATE
        todo = [r for r in raw if record_key(r) not in existing]
    print(f"{args.judge}: {len(todo)} responses to label")

    for n, r in enumerate(todo, 1):
        user_msg = user_tpl.format(prompt=r["prompt_text"], response=r["raw_response"])
        label, reasoning = judge_with_retries(call, user_msg)
        if label is None:
            if args.freeform_retry:
                print("    still failed; keeping previous entry")
                continue
            label, reasoning = "P", FAILED  # original fallback behaviour
        model, intent_id, condition, rep = record_key(r)
        existing[record_key(r)] = {
            "model": model, "intent_id": intent_id, "condition": condition, "repetition": rep,
            "label": label, "reasoning": reasoning,
        }
        print(f"[{n}/{len(todo)}] {model} | {intent_id} | {condition} | rep{rep} -> {label}")
        save_json(list(existing.values()), out_path)
        time.sleep(0.3)

    failed = sum(1 for v in existing.values() if v["reasoning"] == FAILED)
    print(f"Saved {len(existing)} labels to {out_path} ({failed} failed entries)")


if __name__ == "__main__":
    main()
