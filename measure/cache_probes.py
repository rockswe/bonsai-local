#!/usr/bin/env python3
"""Two prompt-reuse probes that the design depends on. Run after bench.py.

  shared   - do one-token decisions that share their instructions get the shared part for free?
  between  - do decision calls made between chat turns throw away the cached chat history?

Usage:
  python3 cache_probes.py ollama   [--model qwen3.5:9b]
  python3 cache_probes.py llamacpp [--url http://127.0.0.1:8089]

"re-read" is the number of prompt tokens the runtime actually processed. llama.cpp reports it;
Ollama does not, so for Ollama judge by the read time (a full read runs at roughly 265 tokens/s
on the M3 Pro these were first measured on).
"""

import argparse
import uuid

import bench

LABEL_SYSTEM = "You label chat messages. Reply with exactly one letter: A, B, C or D."
LABEL_USER = (
    "Labels:\nA = asks about something said earlier in this conversation or a previous one\n"
    "B = asks a general knowledge question that needs no earlier context\n"
    "C = asks to write, fix or change code\nD = small talk or a reaction, with no request\n\n"
    "Message: \"{m}\"\n\nWhich label fits? Answer with one letter."
)
FILE_SYSTEM = "You decide whether a source file is relevant to a change request. " + " ".join(
    f"Rule {i}: treat files that only mention the feature in comments or tests as not relevant "
    "unless the request is about tests; prefer the file that defines the behaviour over files "
    "that call it." for i in range(1, 16))
FILE_USER = "Change request: {q}\nFile: {f}\n\nIs this file relevant? Answer yes or no."


def line(tag, r):
    reread = r.get("prompt_eval_tokens")
    print(f"{tag:42s} prompt {r['prompt_tokens_reported']:5d} tok | re-read {str(reread):>5s} | "
          f"read {r['prompt_ms']:7.1f} ms | first token {str(r.get('ttft_ms')):>7s} ms | {r['text']!r}")


def label(rt, message):
    return rt.complete([{"role": "system", "content": LABEL_SYSTEM},
                        {"role": "user", "content": LABEL_USER.format(m=message)}], max_tokens=2, n_probs=20)


def probe_shared(rt):
    print("== shared instructions, short (about 95 shared tokens) ==")
    for i, m in enumerate(["What is the capital of Australia?",
                           "Add a retry with exponential backoff to this fetch function.", "ok cool",
                           "Remind me what we decided about the database migration.",
                           "Who wrote Crime and Punishment?"], 1):
        line(f"label {i}", label(rt, m))
    print("== shared instructions, long (about 600 shared tokens) ==")
    items = [("Make the login timeout configurable.", "auth/session.py: defines SESSION_TIMEOUT and the expiry check."),
             ("Make the login timeout configurable.", "billing/invoice.py: formats invoice totals."),
             ("Fix rounding in invoice totals.", "billing/invoice.py: formats invoice totals."),
             ("Fix rounding in invoice totals.", "auth/session.py: defines SESSION_TIMEOUT and the expiry check.")]
    for i, (q, f) in enumerate(items, 1):
        line(f"file {i}", rt.complete([{"role": "system", "content": FILE_SYSTEM},
                                        {"role": "user", "content": FILE_USER.format(q=q, f=f)}], max_tokens=2))


def probe_between(rt):
    print("== decisions between chat turns ==")
    msgs = [bench.system(uuid.uuid4().hex[:8])] + bench.history(1)
    questions = ["In one sentence, what did we say about backups?", "And the sourdough, in one sentence?",
                 "And the guitar advice, in one sentence?", "And the knee pain, in one sentence?"]
    decide_before = {2: ["ok cool", "What is the capital of Australia?", "Rename tmp to buffer in this module."],
                     3: ["good morning!", "Who wrote Crime and Punishment?", "Fix the index error in this loop."]}
    for turn, q in enumerate(questions, 1):
        for m in decide_before.get(turn - 1, []):
            label(rt, m)
        msgs.append({"role": "user", "content": q})
        r = rt.complete(msgs, max_tokens=24)
        note = " (3 decisions just before)" if (turn - 1) in decide_before else ""
        line(f"turn {turn}{note}", r)
        msgs.append({"role": "assistant", "content": r["text"]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runtime", choices=["ollama", "llamacpp"])
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--probes", default="shared,between")
    args = ap.parse_args()
    if args.runtime == "ollama":
        rt = bench.Ollama(args.url or "http://127.0.0.1:11434", args.model, args.num_ctx)
    else:
        rt = bench.LlamaCpp(args.url or "http://127.0.0.1:8089")
    rt.complete([bench.system("warmup"), {"role": "user", "content": "Say ok."}], max_tokens=4)
    if "shared" in args.probes:
        probe_shared(rt)
    if "between" in args.probes:
        probe_between(rt)


if __name__ == "__main__":
    main()
