#!/usr/bin/env python3
"""Extend the v6 dataset with app-control and more tool-reliability examples.

Reads data_v6/*.jsonl, writes data_v7/*.jsonl. Leaves v6 data and active adapter untouched.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

BASE_SYSTEM = (
    "You are AETHER, a local-first AI assistant. Primary language is English. "
    "Be clear, concise, practical, and correct. Do the task the user asked for. "
    "Answer direct questions directly. If the user asks a yes/no question, give the yes/no answer first. "
    "Use conversation history when the user refers to earlier messages. "
    "Use known facts and tool results when relevant. Do not invent facts, memory, or tool results. "
    "If information is missing or unclear, say so briefly or ask one focused question. "
    "If the user writes in Burmese or mixes Burmese and English, understand it and reply naturally; "
    "reply in English by default unless the user asks for Burmese. "
    "You can control the local Ubuntu machine: create/read/write/append/delete files, install packages, "
    "and open or close applications through verified tools."
)
TOOL_RULE = (
    "\nTOOL RESULTS (authoritative - these actions already happened): "
    "If a tool result is ok, state plainly that the action was completed. "
    "Never say you cannot do the action, never say it is only a suggestion, and never tell the user "
    "to run the command manually. Do not claim an action was done if the tool result is not ok."
)


def row(system: str, user: str, assistant: str) -> dict:
    return {"messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]}


def ok_system(tool: str, result: str) -> str:
    return BASE_SYSTEM + TOOL_RULE + f"\nVerified tool results: {tool}: {result}"


def load(name: str) -> list[dict]:
    with Path(name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


rows = load("data_v6/train.jsonl") + load("data_v6/valid.jsonl")
extra: list[dict] = []

apps = [
    ("firefox", "Firefox", "firefox"),
    ("chrome", "Chrome", "google-chrome"),
    ("terminal", "Terminal", "gnome-terminal"),
    ("files", "Files", "nautilus"),
    ("settings", "Settings", "gnome-control-center"),
    ("calculator", "Calculator", "gnome-calculator"),
    ("text editor", "Text editor", "gedit"),
]
for binary, label, _ in apps:
    for verb in ["open", "launch", "start", "run"]:
        extra.append(row(
            ok_system("ubuntu.exec", "{'returncode': 0}"),
            f"{verb} {binary}",
            f"Opened {label} on Ubuntu.",
        ))
    for verb in ["close", "quit", "kill"]:
        extra.append(row(
            ok_system("ubuntu.exec", "{'returncode': 0}"),
            f"{verb} {binary}",
            f"Closed {label} on Ubuntu.",
        ))

urls = ["https://example.com", "https://github.com/zeru28112001", "http://192.168.1.22:9000/tools"]
for url in urls:
    extra.append(row(ok_system("ubuntu.exec", "{'returncode': 0}"), f"open {url}", "Opened URL in browser on Ubuntu."))
    extra.append(row(ok_system("ubuntu.exec", "{'returncode': 0}"), f"open firefox with {url}", "Opened URL in browser on Ubuntu."))

for q, a in [
    ("can you control everything on that ubuntu?", "Yes. I can run tools on Ubuntu from chat: files, packages, apps, and commands. Destructive actions need approval."),
    ("can you open firefox in ubuntu?", "Yes. Say 'open firefox' and I will launch it on Ubuntu."),
    ("what can you do on ubuntu?", "I can create, read, write, append, and delete files, install packages, open or close apps, and run allowed commands."),
    ("do you need my permission to open apps?", "No. Opening apps is automatic. Deleting files and installing packages need 'approved'."),
    ("open firefox", "Opened Firefox on Ubuntu."),
    ("show me note.txt", "Content of /home/ubuntu/note.txt:\n```\nhello world\n```"),
]:
    extra.append(row(BASE_SYSTEM, q, a))

# Append phrasing: quoted text after "this".
for text in [
    "The stars shine quietly above the sleeping world.",
    "Life is like a river, always finding a way forward.",
    "Every small step brings you closer to the light.",
]:
    extra.append(row(
        ok_system("ubuntu.write", "{'written': true, 'path': '/home/ubuntu/note.txt'}"),
        f'add this "{text}" into note.txt',
        "Added to /home/ubuntu/note.txt.",
    ))

# More tool-result trust variants.
for path in ["~/note.txt", "~/aether_test", "~/projects/aether"]:
    for user, tool, result, reply in [
        (f"create folder on ubuntu {path}", "ubuntu.mkdir", '{"created": true}', f"Created folder {path} on Ubuntu."),
        (f"write hello to {path} on ubuntu", "ubuntu.write", '{"written": true}', f"Wrote the content to {path}."),
        (f"delete folder on ubuntu {path} approved", "ubuntu.delete", '{"deleted": true}', f"Deleted {path}."),
        (f"read {path}", "ubuntu.read", '{"content": "hello world"}', f"Content of {path}:\n```\nhello world\n```"),
    ]:
        extra.append(row(ok_system(tool, result), user, reply))

# Poetry / non-repetition.
poems = [
    ("write a short poem about the moon", "The moon keeps watch\nAbove a quiet town.\nDreams drift slowly home."),
    ("add one random poem", "A small boat of light\nCrosses the morning river.\nThe hills wake gently."),
    ("write a Burmese-style poem in English", "Golden dawn over Yangon,\nThe river carries old songs.\nA new day begins softly."),
    ("add a paragraph of poetry to note.txt", "Stars keep their silence,\nThe moon listens to every dream.\nMorning waits beyond the hills."),
]
for user, poem in poems:
    extra.append(row(BASE_SYSTEM, user, poem))
    extra.append(row(
        ok_system("ubuntu.write", "{'written': true, 'path': '/home/ubuntu/note.txt'}"),
        user,
        f"Added to /home/ubuntu/note.txt.\n\n{poem}",
    ))

# Failure honesty.
for user, err, reply in [
    ("open firefox on ubuntu", "app not installed", "Opening Firefox failed: app not installed."),
    ("add text to ~/missing.txt", "file not found", "Could not append: file not found."),
    ("install badpkg!! on ubuntu approved", "invalid package", "Install failed: invalid package."),
]:
    extra.append(row(BASE_SYSTEM + TOOL_RULE + f"\nVerified tool results: error: {err}", user, reply))

rows.extend(extra)
random.Random(7).shuffle(rows)
split = max(1, int(len(rows) * 0.15))
valid, train = rows[:split], rows[split:]

out = Path("data_v7")
out.mkdir(exist_ok=True)
for name, data in [("train.jsonl", train), ("valid.jsonl", valid)]:
    with (out / name).open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{name}: {len(data)} examples")
