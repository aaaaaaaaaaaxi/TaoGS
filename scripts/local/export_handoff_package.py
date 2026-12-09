#!/usr/bin/env python3
"""Export one conversation into a handoff package another account can read.

A MiniMax Code conversation belongs to the profile that produced it: the
messages live under that profile's own data directory and the row that puts
the conversation in the sidebar lives in that profile's index database.
Copying the files across profiles therefore does not move the conversation,
and the product offers no operation that does.

What does cross profiles is a file.  This script writes one: the full
history in a readable form, the raw ledger next to it, and a README that
says what the receiving side has to do with them.

The ledger is read from a directory the caller supplies, so the copy that
leaves the runtime is the caller's decision:

    cp <ledger>/messages.jsonl /tmp/ledger/messages.jsonl
    python export_handoff_package.py --from-dir /tmp/ledger --out <dir>

Usage:
  python export_handoff_package.py --from-dir <dir> --out <dir>

The output directory is created with the group bit set, so another member
of the group can list it, and the files are group readable.
"""

import argparse
import ast
import json
import os
import shutil
import stat
from pathlib import Path

DEFAULT_MAX = 1500


def load_messages(path):
    """The ledger stores each message as a Python repr inside JSON."""
    out = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except ValueError:
                continue
            message = raw.get("message")
            if isinstance(message, str):
                try:
                    message = ast.literal_eval(message)
                except (ValueError, SyntaxError):
                    message = {"role": "unparsable", "content": message}
            out.append(message)
    return out


def block_text(block):
    kind = block.get("type")
    if kind == "text":
        return block.get("text", "")
    if kind == "thinking":
        return block.get("thinking", "")
    return ""


def tool_call_line(block):
    name = block.get("name") or block.get("toolName") or "tool"
    args = block.get("arguments") or block.get("input") or {}
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    args = " ".join(args.split())
    if len(args) > 400:
        args = args[:400] + " ..."
    return "- **%s** `%s`" % (name, args)


def tool_result_line(block, max_chars):
    text = block.get("text") or block.get("content") or ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    text = " ".join(text.split())
    if len(text) > max_chars:
        text = text[:max_chars] + " ... (truncated, full text in messages.jsonl)"
    return "- %s" % text


def render(messages, max_chars):
    lines = []
    index = 0
    for message in messages:
        role = message.get("role", "?")
        content = message.get("content")

        if role == "compactionSummary":
            summary = message.get("summary", "")
            index += 1
            lines.append("\n### <- context compaction summary #%d\n\n```markdown\n%s\n```\n"
                         % (index, summary))
            continue

        if role == "user":
            index += 1
            parts = [block_text(b) for b in (content or [])]
            body = "\n\n".join(p for p in parts if p).strip()
            lines.append("\n### [%d] USER\n\n%s\n" % (index, body))
            continue

        if role == "custom":
            index += 1
            body = str(content or "").strip()
            lines.append("\n### [%d] SYSTEM INJECTED\n\n```\n%s\n```\n" % (index, body))
            continue

        if role == "assistant":
            index += 1
            texts, calls = [], []
            for block in content or []:
                kind = block.get("type")
                if kind == "text":
                    texts.append(block_text(block))
                elif kind == "toolCall":
                    calls.append(tool_call_line(block))
            body = "\n\n".join(t for t in texts if t.strip()).strip()
            chunk = "\n### [%d] ASSISTANT\n" % index
            if body:
                chunk += "\n%s\n" % body
            if calls:
                chunk += "\nCalls:\n" + "\n".join(calls) + "\n"
            lines.append(chunk)
            continue

        if role == "toolResult":
            results = []
            for block in content or []:
                if isinstance(block, dict) and block.get("type") in (None, "text"):
                    results.append(tool_result_line(block, max_chars))
            if results:
                lines.append("\n<details><summary>tool results</summary>\n\n"
                             + "\n".join(results) + "\n\n</details>\n")
            continue

        index += 1
        lines.append("\n### [%d] %s\n\n```\n%s\n```\n"
                     % (index, role,
                        json.dumps(message, ensure_ascii=False, indent=2)[:max_chars]))
    return "".join(lines)


def make_group_readable(path):
    """Group readable, and setgid on directories so new files inherit."""
    for root, dirs, files in os.walk(path):
        os.chmod(root, 0o2770)
        for name in files:
            target = os.path.join(root, name)
            mode = os.stat(target).st_mode
            os.chmod(target, (mode | stat.S_IRGRP) & 0o7775)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", required=True,
                        help="directory holding the ledger file to export")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tool-chars", type=int, default=DEFAULT_MAX)
    args = parser.parse_args()

    conv_dir = Path(args.from_dir)
    ledger = conv_dir / "messages.jsonl"
    if not ledger.is_file():
        raise SystemExit("no messages.jsonl in %s" % conv_dir)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    messages = load_messages(ledger)
    (out / "history.md").write_text(
        "# Conversation history export\n\n"
        "Source directory: `%s`\n\n"
        "Messages: %d\n\n---\n\n" % (conv_dir.name, len(messages))
        + render(messages, args.max_tool_chars)
    )
    shutil.copy2(ledger, out / "messages.jsonl")

    (out / "README.md").write_text(
        "# Handoff package\n\n"
        "This directory is a complete handoff of one conversation, meant for "
        "another account or another project to pick up.\n\n"
        "- `history.md` -- the readable history (user messages, assistant "
        "replies, tool calls, compaction summaries)\n"
        "- `messages.jsonl` -- the raw ledger, with untruncated tool results\n\n"
        "The receiving side says, in its own conversation:\n\n"
        "    read <absolute path of this directory>/README.md and history.md, "
        "and continue the work from there\n"
    )

    make_group_readable(str(out))
    print("written: %s" % out)
    print("  history.md      %d bytes" % (out / "history.md").stat().st_size)
    print("  messages.jsonl  %d bytes" % (out / "messages.jsonl").stat().st_size)


if __name__ == "__main__":
    main()
