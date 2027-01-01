#!/usr/bin/env python3
"""Split <think> reasoning from the answer, shared by the generative evals."""

from __future__ import annotations


def split_think(text: str, opened: bool = False) -> tuple[str, str]:
    """(reasoning, content) of a reply, as split_thinking does for <think> tags.

    |opened|: the prompt already wrote <think>, so the reply starts inside it. The
    tag is put back first, as ChatFormat does, or reasoning that never closes
    would be read as the answer.
    """
    if opened and not text.lstrip().startswith("<think>"):
        text = "<think>" + text
    reasoning, content, pos = [], [], 0
    while True:
        start = text.find("<think>", pos)
        end = text.find("</think>", pos)
        if end != -1 and (start == -1 or end < start):
            # Starts inside the block (the prompt opened it).
            reasoning.append(text[pos:end])
            pos = end + len("</think>")
            continue
        if start == -1:
            content.append(text[pos:])
            break
        content.append(text[pos:start])
        end = text.find("</think>", start)
        if end == -1:
            reasoning.append(text[start + len("<think>"):])
            break
        reasoning.append(text[start + len("<think>"):end])
        pos = end + len("</think>")
    return "\n\n".join(r.strip() for r in reasoning).strip(), "".join(content).strip()
