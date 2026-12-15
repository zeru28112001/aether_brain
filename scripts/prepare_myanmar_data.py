#!/usr/bin/env python3
"""Prepare Myanmar LoRA data from AETHER examples + a public Q&A dataset.

Source: chuuhtetnaing/myanmar-instruction-tuning-dataset
https://huggingface.co/datasets/chuuhtetnaing/myanmar-instruction-tuning-dataset

Rows are fetched through the Hugging Face datasets-server JSON API, so no
extra Python packages are required. Run from the project root:

    python3 scripts/prepare_myanmar_data.py
"""

from __future__ import annotations

import json
import random
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Iterable

DATASET = "chuuhtetnaing/myanmar-instruction-tuning-dataset"
API = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100
PAGES = 5
EXTRA_TRAIN = 270
EXTRA_VALID = 30

SYSTEM = (
    "You are AETHER, a local-first AI assistant. Reply in clear, natural Burmese only. "
    "Be concise. Use the known facts below to answer the user's question directly. "
    "Do not invent details. If a fact is not available, say you do not know."
)

FACT_EXAMPLES = [
    (
        "ငါကိုသိလား",
        "ဟုတ်ကဲ့ပါ။ သင့်အကြောင်း ကျွန်တော် မှတ်ထားပါတယ်။ သင့် project နာမည်က Atlas ဖြစ်ပါတယ်။",
        SYSTEM + "\nKnown facts: My project name is Atlas",
    ),
    (
        "အရင်က project နာမည်က ဘာလဲ",
        "သင်အရင်ပြောခဲ့တဲ့ project နာမည်က Atlas ဖြစ်ပါတယ်။",
        SYSTEM + "\nKnown facts: My project name is Atlas",
    ),
    (
        "ကျွန်တော့် project အကြောင်း မှတ်မိလား",
        "မှတ်မိပါတယ်။ သင့် project နာမည်က Atlas ဖြစ်ပါတယ်။",
        SYSTEM + "\nKnown facts: My project name is Atlas",
    ),
    (
        "မင်းက ဘာလုပ်နိုင်လဲ",
        "ကျွန်တော်က မေးခွန်းဖြေခြင်း၊ အစီအစဉ်ချခြင်း၊ memory ကနေ အရင်အချက်အလက် ပြန်ရှာခြင်းနဲ့ tool တွေ သုံးခြင်းတို့မှာ ကူညီနိုင်ပါတယ်။",
        SYSTEM,
    ),
    (
        "system status စစ်ပေးပါ",
        "AETHER အခြေအနေကောင်းပါတယ်။ MLX model အဆင်သင့်၊ PostgreSQL memory ချိတ်ထားပြီး tools တွေလည်း အဆင်သင့်ပါ။",
        SYSTEM + "\nVerified results: system.status: ok",
    ),
]


def fetch_rows() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for page in range(PAGES):
        params = urllib.parse.urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": "train",
                "offset": page * PAGE_SIZE,
                "length": PAGE_SIZE,
            }
        )
        with urllib.request.urlopen(f"{API}?{params}", timeout=60) as response:
            payload = json.load(response)
        for item in payload.get("rows", []):
            row = item.get("row", {})
            user = str(row.get("inputs", "")).strip()
            assistant = str(row.get("targets", "")).strip()
            if user and assistant and len(user) < 500 and len(assistant) < 800:
                rows.append((user, assistant))
    return rows


def load_existing(path: Path) -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    if not path.exists():
        return pairs
    for line in path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        messages = item.get("messages", [])
        if len(messages) != 3:
            continue
        system = str(messages[0].get("content", ""))
        if "Known facts:" not in system and "Verified results:" not in system:
            system = SYSTEM
        pairs.append(
            (
                str(messages[1].get("content", "")),
                str(messages[2].get("content", "")),
                system,
            )
        )
    return pairs


def write_jsonl(path: Path, pairs: Iterable[tuple[str, str, str]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for user, assistant, system in pairs:
            item = {
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
            file.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)

    train = load_existing(data_dir / "train.jsonl")
    valid = load_existing(data_dir / "valid.jsonl")
    seen = {u for u, _, _ in train + valid}

    external = fetch_rows()
    random.Random(42).shuffle(external)
    fresh = [(u, a, SYSTEM) for u, a in external if u not in seen]
    train.extend(fresh[:EXTRA_TRAIN])
    valid.extend(fresh[EXTRA_TRAIN : EXTRA_TRAIN + EXTRA_VALID])
    train.extend(FACT_EXAMPLES)

    write_jsonl(data_dir / "train.jsonl", train)
    write_jsonl(data_dir / "valid.jsonl", valid)
    print(f"train={len(train)} valid={len(valid)} fetched={len(external)}")


if __name__ == "__main__":
    main()
