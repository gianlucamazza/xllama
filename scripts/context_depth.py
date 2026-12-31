#!/usr/bin/env python3
"""Logic of the context-depth recall eval (#816): texts, scoring and decision.

Nothing here talks to a model. Token counts come from a function the caller
passes, so the tests run without one. The command line is
scripts/eval-context-depth.py; the design and the pass rule are in
docs/superpowers/specs/2026-12-31-context-depth-eval-design.md.
"""

from __future__ import annotations

import functools
import json
import random
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from eval_datasets import EvalError, validate_datasets

# Tokens of a string: special tokens parsed, BOS added where the model adds one.
Count = Callable[[str], int]

RESERVED_GENERATION_TOKENS = 250  # kReservedGenerationTokens, prompt_budget.h


@dataclass(frozen=True)
class Fact:
    id: str
    kind: str  # "literal" | "indirect"
    depth: float
    lead: bool  # comes first of the two facts at its depth
    sentence: str
    neutral: str  # replaces |sentence| in the absent control
    question: str
    expected: str
    others: tuple[str, ...]  # the other answers of this kind in the same text


@dataclass(frozen=True)
class Document:
    text: str
    tokens: int
    actual_depth: dict[str, float]  # by Fact.id


def load_spec(path: Path) -> dict:
    spec = json.loads(path.read_text(encoding="utf-8"))
    validate_datasets(spec["datasets"])
    for key in ("pairs", "archives", "people"):
        if len(spec[key]) < spec["texts"]:
            raise EvalError(f"spec needs at least {spec['texts']} {key}")
    for key, values in (("cities", [p["city"] for p in spec["pairs"]]),
                        ("places", [p["place"] for p in spec["pairs"]]),
                        ("archives", spec["archives"]), ("people", spec["people"])):
        if len(set(values)) != len(values):
            raise EvalError(f"spec repeats one of its {key}")
    return spec


def reply_reserve(n_ctx: int, n_predict: int) -> int:
    """Tokens xllama keeps free for the reply (src/bridge/prompt_budget.cpp)."""
    return max(n_predict, min(max(n_ctx // 2, 0), RESERVED_GENERATION_TOKENS)) + 1


def prompt_budget(n_ctx: int, n_predict: int) -> int:
    return n_ctx - reply_reserve(n_ctx, n_predict)


def facts_for(spec: dict, text: int) -> list[Fact]:
    """The ten facts of one text, in asking order: literal by depth, then indirect."""
    rng = random.Random(f"{spec['seed']}-{text}")
    depths = spec["depths"]
    codes = [str(c) for c in rng.sample(range(100000, 1000000), len(depths))]
    people = rng.sample(spec["people"], len(depths))
    facts = []
    for kind, answers in (("literal", codes), ("indirect", people)):
        for d, depth in enumerate(depths):
            # Over the texts, every pair and archive falls once at each depth.
            i = (text + 4 * d) % spec["texts"]
            if kind == "literal":
                values = {"name": spec["archives"][i], "code": codes[d]}
            else:
                values = {"name": people[d], **spec["pairs"][i]}
            facts.append(Fact(
                id=f"t{text:02d}-d{d}-{kind}", kind=kind, depth=depth,
                lead=((text + d) % 2 == 0) == (kind == "literal"),
                sentence=spec[kind]["sentence"].format(**values),
                neutral=spec[kind]["neutral"].format(**values),
                question=spec[kind]["question"].format(**values),
                expected=answers[d], others=tuple(a for a in answers if a != answers[d])))
    return facts


def sampled_fact(spec: dict, text: int) -> Fact:
    """The one literal fact of |text| that the cold check and the single control ask.

    The step of two spreads all twenty archives over the texts; a plain
    text % 5 would meet the pairing rule of facts_for and ask only four.
    """
    return facts_for(spec, text)[2 * text % len(spec["depths"])]


@functools.lru_cache(maxsize=1)
def _clean_abstracts(corpus: Path, banned: str, low: int, high: int) -> list[list[str]]:
    """The usable sentences of every abstract; the same for all texts of a build."""
    pattern = re.compile(banned, re.IGNORECASE)
    with corpus.open(encoding="utf-8") as f:
        abstracts = [json.loads(line)["text"] for line in f if line.strip()]
    return [[s for s in re.split(r"(?<=[.!?])\s+", a.strip())
             if low <= len(s.split()) <= high and not pattern.search(s)] for a in abstracts]


def filler(spec: dict, corpus: Path, text: int) -> list[str]:
    """Sentences of the shuffled abstracts that cannot be taken for a fact."""
    words = spec["archives"] + spec["people"] + [p["city"] for p in spec["pairs"]]
    words += [p["place"].removeprefix("the ") for p in spec["pairs"]]
    banned = r"\b(?:" + "|".join(map(re.escape, words)) + r")\b|\d{6}|\d{3},\d{3}"
    abstracts = list(_clean_abstracts(corpus, banned, *spec["sentence_words"]))
    random.Random(f"{spec['seed']}-{text}-filler").shuffle(abstracts)
    return [s for abstract in abstracts for s in abstract]


def render(spec: dict, prompt: dict, document: str, question: str) -> str:
    # Not str.format: the text may hold braces.
    before, after = spec["user_turn"].split("{document}")
    return prompt["head"] + before + document + after.replace("{question}", question) + prompt["tail"]


def _place(spec: dict, sentences: list[str], facts: list[Fact], weight: Count) -> str:
    """The sentences with each depth's facts at the boundary closest to that depth."""
    groups: dict[float, list[Fact]] = {}
    for f in facts:
        groups.setdefault(f.depth, []).append(f)
    starts = [0]
    for s in sentences:
        starts.append(starts[-1] + weight(s))
    total = starts[-1] + sum(weight(f.sentence) for f in facts)
    at: dict[int, list[str]] = {}
    placed = 0
    for depth in sorted(groups):
        group = sorted(groups[depth], key=lambda f: not f.lead)
        # The facts of a group follow each other: keep both near the target.
        spread = sum(weight(f.sentence) for f in group[:-1])
        target = depth * total - placed - spread / 2
        i = min(range(len(starts)), key=lambda k: abs(starts[k] - target))
        at.setdefault(i, []).extend(f.sentence for f in group)
        placed += sum(weight(f.sentence) for f in group)
    out = []
    for i in range(len(sentences) + 1):
        out += at.get(i, [])
        out += sentences[i:i + 1]
    return " ".join(out)


def build_document(spec: dict, prompt: dict, sentences: list[str], facts: list[Fact],
                   budget: int, count: Count, check_depth: bool = True) -> Document:
    """The longest text whose rendered prompt fits |budget| with every question."""
    empty = count("")  # the BOS, where the model adds one
    memo: dict[str, int] = {}

    def weight(s: str) -> int:
        if s not in memo:
            memo[s] = count(s) - empty
        return memo[s]

    def size(n: int, questions: list[str]) -> int:
        text = _place(spec, sentences[:n], facts, weight)
        return max(count(render(spec, prompt, text, q)) for q in questions)

    questions = [f.question for f in facts]
    longest = max(questions, key=weight)
    # Double first: only sentences near the length needed are ever counted.
    low, high = 0, 1
    while high < len(sentences) and size(high, [longest]) <= budget:
        low, high = high, high * 2
    high = min(high, len(sentences))
    while low < high:
        mid = (low + high + 1) // 2
        if size(mid, [longest]) <= budget:
            low = mid
        else:
            high = mid - 1
    while low > 0 and size(low, questions) > budget:
        low -= 1
    if low == 0:
        raise EvalError(f"the facts leave no room for filler in {budget} tokens")
    if low == len(sentences):
        raise EvalError(f"not enough filler for {budget} tokens")
    text = _place(spec, sentences[:low], facts, weight)
    tokens = count(text) - empty
    actual = {}
    for f in facts:
        actual[f.id] = (count(text[:text.index(f.sentence)]) - empty) / tokens
        if check_depth and abs(actual[f.id] - f.depth) > spec["depth_tolerance"]:
            raise EvalError(f"{f.id}: depth {actual[f.id]:.3f}, target {f.depth}")
    return Document(text, tokens, actual)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def score(kind: str, expected: str, others: Sequence[str], answer: str,
          finish: str) -> tuple[bool, bool]:
    """(correct, confused) for an answer without its reasoning.

    Correct: the expected value is the only one given. Confused: the answer
    gives another fact's value. A reply cut by the limit is neither.
    """
    if finish != "stop":
        return False, False
    if kind == "literal":
        found = {n.replace(",", "") for n in
                 re.findall(r"(?<![\d,])(?:\d{6}|\d{3},\d{3})(?!\d|,\d)", answer)}
        return found == {expected}, bool(found & set(others))
    words = set(re.findall(r"\w+", _fold(answer)))
    confused = any(_fold(o) in words for o in others)
    return _fold(expected) in words and not confused, confused


def bootstrap_interval(by_text: list[tuple[int, int]], seed: int,
                       draws: int = 10000) -> tuple[float, float]:
    """95 % interval of the recall, resampling whole (correct, asked) texts."""
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        sample = rng.choices(by_text, k=len(by_text))
        means.append(sum(c for c, _ in sample) / sum(n for _, n in sample))
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def summarize(rows: list[dict], spec: dict) -> dict:
    """Verdict and counts of one model, thinking mode and window.

    |rows| may also hold the model's control rows: they are reported, and only
    long literal answers decide.
    """
    # One result per question: a retry that worked replaces the failed attempt.
    best: dict[tuple, dict] = {}
    for r in rows:
        key = (r["condition"], r["arm"], r["fact_id"])
        if key not in best or best[key]["status"] != "ok":
            best[key] = r
    answered = [r for r in best.values() if r["status"] == "ok"]
    long = [r for r in answered if r["condition"] == "long"]

    def pick(arm: str, kind: str) -> dict[str, dict]:
        return {r["fact_id"]: r for r in long if r["arm"] == arm and r["kind"] == kind}

    def tally(group: list[dict]) -> dict:
        return {"correct": sum(r["correct"] for r in group),
                "confused": sum(r["confused"] for r in group), "asked": len(group)}

    def per_depth(group: dict[str, dict]) -> list[int]:
        return [sum(r["correct"] for r in group.values() if r["depth"] == d)
                for d in spec["depths"]]

    def passes(group: dict[str, dict]) -> bool:
        return (sum(r["correct"] for r in group.values()) >= spec["pass"]["literal_correct"]
                and min(per_depth(group)) >= spec["pass"]["per_depth_correct"])

    asked = spec["texts"] * len(spec["depths"])
    arm = "served" if any(r["arm"] == "served" for r in long) else "reused"
    decided, cold = pick(arm, "literal"), pick("cold", "literal")
    changed = sum(cold[i]["correct"] != decided[i]["correct"] for i in cold if i in decided)
    if len(decided) < asked:
        verdict = "incomplete"
    elif not passes(decided):
        verdict = "fail"
    elif arm == "served":
        verdict = "pass"
    elif len(cold) == asked:
        decided = cold
        verdict = "pass" if passes(cold) else "fail"
    elif any(sampled_fact(spec, t).id not in cold for t in range(spec["cold_texts"])):
        verdict = "incomplete"
    else:
        verdict = "needs-cold" if changed else "pass"

    by_text: dict[int, list[int]] = {}
    for r in decided.values():
        n = by_text.setdefault(r["text"], [0, 0])
        n[0] += r["correct"]
        n[1] += 1
    indirect = tally(list(pick(arm, "indirect").values()))
    controls = {}
    for condition in ("short", "absent", "single"):
        group = [r for r in answered if r["condition"] == condition]
        if group:
            controls[condition] = {k: tally([r for r in group if r["kind"] == k])
                                   for k in ("literal", "indirect")}
    return {
        "verdict": verdict,
        "literal": sum(r["correct"] for r in decided.values()),
        "asked": len(decided),
        "per_depth": per_depth(decided),
        "indirect": {"correct": indirect["correct"], "asked": indirect["asked"]},
        "confused": sum(r["confused"] for r in decided.values()),
        "interval": (bootstrap_interval([tuple(n) for n in by_text.values()], spec["seed"])
                     if by_text else None),
        "cold_changed": changed,
        "controls": controls,
    }


def useful_context(cells: dict[int, dict], windows: list[int]) -> int | None:
    """The largest window that passes together with every smaller tested one."""
    best = None
    for n_ctx in sorted(windows):
        if cells.get(n_ctx, {}).get("verdict") != "pass":
            break
        best = n_ctx
    return best
