#!/usr/bin/env python3
"""
Convert a Claude Code JSONL session transcript to a readable Markdown file.

Usage: python3 scripts/export_transcript.py
"""

import json
import re
from datetime import datetime, timezone

JSONL_PATH = "/root/.claude/projects/-home-user-snap-to-cut/3836054d-a21c-45c6-ab73-31b45f3f03f9.jsonl"
OUTPUT_PATH = "/home/user/snap-to-cut/conversation.md"


def strip_xml_tags(text: str) -> str:
    """Remove <system-reminder>...</system-reminder> and similar XML tag blocks."""
    # Remove block-level XML tags (multiline)
    text = re.sub(r"<system-reminder>.*?</system-reminder>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[a-z][a-z0-9_-]*(?:\s[^>]*)?>.*?</[a-z][a-z0-9_-]*>", "", text, flags=re.DOTALL)
    # Collapse multiple blank lines left by removals
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text(content) -> str:
    """Extract plain text from a content field (string or list of blocks)."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            # Only include text blocks; skip tool_use, tool_result, thinking, etc.
            if btype == "text":
                text = block.get("text", "")
                if text.strip():
                    parts.append(text.strip())
        return "\n\n".join(parts)

    return ""


def main():
    messages = []  # list of (role, text, timestamp)

    with open(JSONL_PATH) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj_type = obj.get("type")
            timestamp = obj.get("timestamp", "")

            if obj_type not in ("user", "assistant"):
                continue

            msg = obj.get("message", {})
            role = msg.get("role", obj_type)  # fallback to obj_type
            content = msg.get("content", "")

            text = extract_text(content)

            # For user messages: strip XML tag blocks
            if role == "user":
                text = strip_xml_tags(text)

            # Skip empty messages (tool-only turns, etc.)
            if not text:
                continue

            messages.append((role, text, timestamp))

    # Build Markdown
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Snap to Cut — Session Transcript",
        f"_Exported: {now}_",
        "",
        "---",
        "",
    ]

    for role, text, _ts in messages:
        heading = "## User" if role == "user" else "## Assistant"
        lines.append(heading)
        lines.append("")
        lines.append(text)
        lines.append("")
        lines.append("---")
        lines.append("")

    output = "\n".join(lines)

    with open(OUTPUT_PATH, "w") as f:
        f.write(output)

    print(f"Wrote {len(messages)} messages to {OUTPUT_PATH}")
    print(f"File size: {len(output):,} bytes")


if __name__ == "__main__":
    main()
