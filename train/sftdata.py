"""Per-turn training samples from the paper's released RLM traces.

Follows the paper's own data scripts (harness-cg/training/sft/build_source_rows.py and
build_turn_mix.py): each sample is one assistant turn with everything before it as context, and the
loss falls on that turn only. This file needs no model libraries, so it can be tested on any machine.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------- how past replies are written
#
# Qwen3.5's chat template writes the empty think block only in front of replies that come after the
# last user message; older replies lose it. Each new prompt then differs from the one before at the
# start of the newest reply, and a model server that can only continue a prompt reads that reply
# twice. The template of the paper's RLM-27B keeps the block on every reply unless told otherwise
# (harness-cg/training/qwen3.8_nothink_chat_template.jinja). "keep-think" below is the 9B's own
# template with that one condition, so training and evaluation can use the layout bonsai/prompt.py
# writes on the Mac.

HISTORY_LAYOUTS = ("template", "keep-think")
_DROPS_OLD_THINK_BLOCKS = "{%- if loop.index0 > ns.last_query_index %}"
_KEEPS_THINK_BLOCKS = ("{%- if preserve_thinking is undefined or preserve_thinking is true "
                       "or loop.index0 > ns.last_query_index %}")


def keep_think_template(template: str) -> str:
    """The chat template, changed so that every past reply keeps its think block."""
    if _KEEPS_THINK_BLOCKS in template:
        return template
    if template.count(_DROPS_OLD_THINK_BLOCKS) != 1:
        raise ValueError("this chat template does not have the one line the keep-think layout changes; "
                         "it is not the Qwen3.5 template this was written for")
    return template.replace(_DROPS_OLD_THINK_BLOCKS, _KEEPS_THINK_BLOCKS)


def read_chat_template(model_dir: str) -> str:
    """The chat template of a downloaded model folder (a file of its own, or a field of the tokenizer's settings)."""
    own = Path(model_dir, "chat_template.jinja")
    if own.exists():
        return own.read_text()
    template = json.loads(Path(model_dir, "tokenizer_config.json").read_text()).get("chat_template")
    if not isinstance(template, str):
        raise ValueError(f"no chat template found in {model_dir}")
    return template


def plain_template(template: str) -> str:
    """The reverse of keep_think_template: the model's own template again."""
    return template.replace(_KEEPS_THINK_BLOCKS, _DROPS_OLD_THINK_BLOCKS)


def layout_of(template: str) -> str:
    """Which of the two layouts a chat template writes."""
    return "keep-think" if _KEEPS_THINK_BLOCKS in template else "template"


def chat_template_for(layout: str, template: str) -> str:
    if layout not in HISTORY_LAYOUTS:
        raise ValueError(f"history must be one of {HISTORY_LAYOUTS}, not {layout!r}")
    return keep_think_template(template) if layout == "keep-think" else plain_template(template)


def gguf_chat_template(path: str) -> str:
    """The chat template stored in a llama.cpp model file (read from the file's header; the weights are not touched)."""
    import struct

    sizes = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        f.read(4)                                            # format version
        _tensors, entries = struct.unpack("<QQ", f.read(16))

        def text() -> bytes:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n)

        def value(kind: int):
            if kind in sizes:
                return struct.unpack(sizes[kind], f.read(struct.calcsize(sizes[kind])))[0]
            if kind == 8:
                return text()
            if kind == 9:
                item_kind, count = struct.unpack("<IQ", f.read(12))
                if item_kind in sizes:                       # numbers: step over them in one go
                    f.seek(count * struct.calcsize(sizes[item_kind]), 1)
                else:
                    for _ in range(count):
                        value(item_kind)
                return None
            raise ValueError(f"unknown value type {kind} in {path}")

        for _ in range(entries):
            key = text()
            (kind,) = struct.unpack("<I", f.read(4))
            found = value(kind)
            if key == b"tokenizer.chat_template":
                return found.decode("utf-8")
    raise ValueError(f"{path} holds no chat template")

# Trace groups the paper left out when it trained RLM-27B
# (harness-cg/experiments/sec4.2_synthetic_environments/sft/README.md).
EXCLUDED_DESCRIPTORS = ("loogle-synth-targeted-backtrack", "loogle-synth-targeted-deadline")


def keep_row(row: dict, excluded: tuple[str, ...] = EXCLUDED_DESCRIPTORS, fastest_only: tuple[str, ...] = ()) -> bool:
    """True for a clean root trajectory the recipe trains on. Of a group named in `fastest_only`, only the
    runs marked as the fastest are kept."""
    if str(row.get("clean")) != "True":
        return False
    if row.get("row_kind") == "subcall":
        return False
    group = row.get("descriptor") or ""
    if group in excluded:
        return False
    if group in fastest_only and str(row.get("selected_fastest")) != "True":
        return False
    return any(m["role"] == "assistant" for m in row["messages"])


def task_kind(row: dict) -> str:
    """'code/cg-cannot', 'finance/count', ... from 'loogle-strategy-synth:train:code/cg-cannot:100005'."""
    parts = str(row.get("task_id") or "").split(":")
    return parts[2] if len(parts) > 2 else (row.get("procedure") or "unknown")


def uid(row: dict) -> str:
    return str(row.get("source_uid") or row.get("task_id"))


def turn_samples(row: dict, trim_replies: bool = False) -> list[dict]:
    """One sample per assistant turn: the messages before it, and that turn's text as the target.

    trim_replies: white space at the start and end of every model turn is taken off, in the context and
    in the target. Some of the paper's traces have replies that end in blank lines (82 of 3,098 in the
    part of ctcbench looked at). The chat template drops those when a reply becomes history, while the
    Mac's layout keeps a reply as it was generated; a model trained to end its replies cleanly leaves the
    two nothing to differ on."""
    messages = [{"role": m["role"],
                 "content": m["content"].strip() if trim_replies and m["role"] == "assistant" else m["content"]}
                for m in row["messages"]]
    live_from = int(row.get("train_from_turn") or -1)   # earlier turns are context only when this is > 1
    samples, turn = [], 0
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        turn += 1
        if live_from > 1 and turn < live_from:
            continue
        samples.append({"history": messages[:k], "target": m["content"], "turn": turn,
                        "uid": uid(row), "kind": task_kind(row)})
    return samples


def split_rows(rows: list[dict], holdout_per_kind: int = 1, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Set whole trajectories aside for validation: the same number from each task kind that can spare them."""
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_kind[task_kind(r)].append(r)
    rng = random.Random(seed)
    train, held = [], []
    for kind in sorted(by_kind):
        group = sorted(by_kind[kind], key=uid)
        rng.shuffle(group)
        n = holdout_per_kind if len(group) >= 4 * holdout_per_kind else 0
        held.extend(group[:n])
        train.extend(group[n:])
    return train, held


# ---------------------------------------------------------------------- several families at once
#
# The paper trained RLM-27B on eight families of traces together (a1zhang/synthetic-rlm-sft-data, one
# file per family). Its recipe leaves out five named groups of traces and keeps only the fastest run
# of each "best-of-3" (harness-cg/experiments/sec4.2_synthetic_environments/sft/README.md); with these
# two lists `keep_row` keeps the 6,933 root trajectories that README counts. The sub-call rows of
# one family, which the paper trains with thinking on, are not used here.

ALL_FAMILIES = ("browsecomp_plus", "corpusqa", "ctcbench", "expertlongbench", "longreason", "loogle", "obliq",
                "oolong_real")
EXCLUDED_ALL = EXCLUDED_DESCRIPTORS + ("corpusqa-synth-survey-v2", "longreason-expanded-star-v3", "trick_synth-v6")
FASTEST_ONLY = ("best-of-3",)


def size(sample: dict) -> int:
    """Tokens of a tokenized sample: its context and its target."""
    return len(sample["prompt"]) + len(sample["target"])


def family_share(rows: list[dict], encode_row, budget: int, holdout: int, seed: int, max_tokens: int) -> tuple[list, list, dict]:
    """One family's part of a mix: (training samples, held-out samples, numbers).

    Whole trajectories, in an order fixed by the seed. The first `holdout` are held out. The ones after
    them are taken for training until their samples hold `budget` tokens (0 = all of them), so two
    families of very different size can be given the same weight. A sample over `max_tokens` is left
    out, on both sides. `encode_row` turns a row into its tokenized samples; it is only called for the
    rows that are reached."""
    order = sorted(rows, key=uid)
    random.Random(seed).shuffle(order)

    def fitting(samples: list[dict]) -> list[dict]:
        return [x for x in samples if size(x) <= max_tokens]

    held = [x for r in order[:holdout] for x in fitting(encode_row(r))]
    train, tokens, used, dropped = [], 0, 0, 0
    for r in order[holdout:]:
        if budget and tokens >= budget:
            break
        samples = encode_row(r)
        kept = fitting(samples)
        dropped += len(samples) - len(kept)
        train.extend(kept)
        tokens += sum(map(size, kept))
        used += 1
    return train, held, {"rows": len(rows), "held_rows": min(holdout, len(order)), "train_rows": used,
                         "train_samples": len(train), "held_samples": len(held), "train_tokens": tokens,
                         "train_target_tokens": sum(len(x["target"]) for x in train), "dropped_too_long": dropped}


# ---------------------------------------------------------------------- the paper's hand-over examples
#
# a1zhang/rlm-tail-recursion-sft-data, sft/gated_fake2.jsonl: 7,705 conversations over made-up tasks
# that teach one habit: check the answer with `unlock`, pass the next task to `handoff`, then submit.
# Each kept run of the teacher appears whole, and again cut after its `unlock` turn and after its
# `handoff` turn. The paper trains on the last reply of each row only
# (harness-cg/training/sft/patches/sft_lastturn.py), so a row is one sample here.

HANDOVER_REPO = "a1zhang/rlm-tail-recursion-sft-data"
HANDOVER_FILE = "sft/gated_fake2.jsonl"
_HANDOVER_STEP = {0: "submit", 1: "unlock", 2: "handoff"}       # the row's `trunc` field: which reply it ends on


def handover_chain(row: dict) -> str:
    """The chain a row came from; rows of one chain stay on the same side of a split."""
    return json.dumps(row.get("pool_ids"))


def handover_sample(row: dict) -> dict | None:
    """One sample from a hand-over row: everything before its last reply, and that reply as the target."""
    messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    if len(messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
        return None
    return {"history": messages[:-1], "target": messages[-1]["content"],
            "turn": sum(m["role"] == "assistant" for m in messages),
            "uid": f"{handover_chain(row)}#d{row.get('depth')}",
            "kind": "handover/" + _HANDOVER_STEP.get(row.get("trunc"), "other")}


def split_handover(rows: list[dict], train_samples: int, holdout_chains: int = 12, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(rows to train on, rows held out). Whole chains at a time, in an order fixed by the seed:
    the first `holdout_chains` chains are held out, then chains are taken for training until there
    are `train_samples` rows (0 = none, a negative number = every remaining row)."""
    by_chain: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_chain[handover_chain(r)].append(r)
    order = sorted(by_chain)
    random.Random(seed).shuffle(order)
    held = [r for c in order[:holdout_chains] for r in by_chain[c]]
    train: list[dict] = []
    for c in order[holdout_chains:]:
        if 0 <= train_samples <= len(train):
            break
        train.extend(by_chain[c])
    return (train if train_samples < 0 else train[:train_samples]), held


def spread(samples: list[dict], parts: int) -> list[list[dict]]:
    """Cut a list into `parts` runs of nearly equal length, in order (one run per pass over the data)."""
    size, extra = divmod(len(samples), parts)
    out, start = [], 0
    for i in range(parts):
        end = start + size + (1 if i < extra else 0)
        out.append(samples[start:end])
        start = end
    return out
