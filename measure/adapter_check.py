#!/usr/bin/env python3
"""Does a trained adapter work on this Mac's 4-bit model?

Loads the local model with the adapter attached, then asks it, with the adapter off and on, for
the next turn of a few training-style conversations that were held out from training. Reports how
closely each reply matches what the teacher model wrote, and the speed with the adapter on.

This only generates text. The programs the model writes are compared as text and never run.

Usage (from the project folder):
  python3 measure/adapter_check.py ~/.cache/pocket-rlm/adapters/<adapter>.gguf
  python3 measure/adapter_check.py <adapter.gguf> --long 2 --short 3 --no-baseline

Uses its own server on its own port and a throwaway data folder; the chat app is not touched.
"""

import argparse
import datetime
import difflib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "train"))

TRACES_URL = "https://huggingface.co/datasets/a1zhang/synthetic-rlm-sft-data/resolve/main/data/loogle.jsonl"
TRACES_PATH = os.path.expanduser("~/.cache/pocket-rlm/traces/loogle.jsonl")
PORT = 8731
THINKING_OFF_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def render(history: list[dict]) -> str:
    """The prompt as the model's own template writes it with thinking off, which is what training used.

    The server applies the template; doing it by hand is easy to get subtly wrong (the template trims
    each message, for one).
    """
    prompt = post("/apply-template", {"messages": history, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    if not prompt.endswith(THINKING_OFF_TAIL):
        raise RuntimeError("the server's template did not end the prompt with thinking off: " + repr(prompt[-60:]))
    return prompt


def post(path: str, body, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def held_out_samples() -> list[dict]:
    import sftdata

    if not os.path.exists(TRACES_PATH):
        os.makedirs(os.path.dirname(TRACES_PATH), exist_ok=True)
        print("downloading the released traces (12 MB)")
        urllib.request.urlretrieve(TRACES_URL, TRACES_PATH)
    rows = [json.loads(line) for line in open(TRACES_PATH)]
    kept = [r for r in rows if sftdata.keep_row(r)]
    _, held = sftdata.split_rows(kept, holdout_per_kind=1, seed=0)   # the same split the training run used
    return [s for r in held for s in sftdata.turn_samples(r)]


def pick(samples: list[dict], short: int, long: int) -> list[dict]:
    """A few first turns (short) and a few of the long program turns, from different task kinds."""
    firsts = [s for s in samples if s["turn"] == 1]
    firsts.sort(key=lambda s: (s["kind"].split("/")[0] != "code", len(s["target"])))
    by_family: dict[str, dict] = {}
    for s in sorted(samples, key=lambda s: -len(s["target"])):
        by_family.setdefault(s["kind"].split("/")[0], s)       # the longest turn of each family
    longs = [by_family[f] for f in ("code", "finance", "game", "versions") if f in by_family]
    chosen, seen = [], set()
    for s in firsts[:short] + longs[:long]:
        key = (s["uid"], s["turn"])
        if key not in seen:
            seen.add(key)
            chosen.append(s)
    return chosen


def generate(prompt: str, max_tokens: int) -> dict:
    r = post("/completion", {"prompt": prompt, "n_predict": max_tokens, "temperature": 0, "cache_prompt": True})
    t = r.get("timings") or {}
    return {"text": r.get("content", ""), "stop": r.get("stop_type"), "tokens": t.get("predicted_n"),
            "tokens_per_s": t.get("predicted_per_second"), "read_tokens": t.get("prompt_n"),
            "read_per_s": t.get("prompt_per_second")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", help="the adapter file in llama.cpp's format (.gguf)")
    ap.add_argument("--short", type=int, default=3, help="how many first turns to try")
    ap.add_argument("--long", type=int, default=2, help="how many long program turns to try")
    ap.add_argument("--no-baseline", action="store_true", help="skip the runs with the adapter off")
    ap.add_argument("--context", type=int, default=16384)
    args = ap.parse_args()
    adapter = os.path.abspath(os.path.expanduser(args.adapter))
    if not os.path.exists(adapter):
        print(f"adapter file not found: {adapter}")
        return 1

    home = tempfile.mkdtemp(prefix="bonsai-adapter-check-")
    os.environ["BONSAI_HOME"] = home
    from bonsai import config
    from bonsai.server import Server, ServerStartError, held_elsewhere, model_servers

    held = model_servers()
    if held:                                     # its own server would be a second copy of the model next to that one
        print(held_elsewhere(held))
        return 1
    cfg = config.load({"server": {"port": PORT, "context": args.context, "sleep_idle_seconds": -1,
                                  "extra_args": ["--lora", adapter, "--lora-init-without-apply"]},
                       "chat": {"measure_energy": False}})
    server = Server(cfg)
    results = {"adapter": adapter, "model": cfg["model"]["path"], "samples": []}
    try:
        print("loading the model with the adapter attached", flush=True)
        server.ensure()
        adapters = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/lora-adapters", timeout=10).read())
        print("adapters the server sees:", [(a.get("id"), os.path.basename(a.get("path", "")), a.get("scale"))
                                            for a in adapters])
        samples = pick(held_out_samples(), args.short, args.long)

        for mode in (["off"] if not args.no_baseline else []) + ["on"]:
            post("/lora-adapters", [{"id": 0, "scale": 1.0 if mode == "on" else 0.0}])
            for s in samples:
                prompt = render(s["history"])
                budget = int(len(s["target"]) / 2.6) + 80      # room for the teacher's text, with slack
                started = time.monotonic()
                out = generate(prompt, budget)
                seconds = time.monotonic() - started
                ratio = difflib.SequenceMatcher(None, s["target"], out["text"], autojunk=False).ratio()
                row = {"adapter": mode, "kind": s["kind"], "turn": s["turn"], "target_chars": len(s["target"]),
                       "reply_chars": len(out["text"]), "similarity": round(ratio, 3),
                       "identical": out["text"].strip() == s["target"].strip(), "stop": out["stop"],
                       "reply_tokens": out["tokens"], "tokens_per_s": out["tokens_per_s"],
                       "read_tokens": out["read_tokens"], "read_per_s": out["read_per_s"],
                       "seconds": round(seconds, 1), "reply": out["text"], "target": s["target"]}
                results["samples"].append(row)
                print(f"adapter {mode:3s} | {s['kind']:24s} turn {s['turn']} | target {len(s['target']):5d} chars | "
                      f"similarity {ratio:.2f}{' (identical)' if row['identical'] else ''} | "
                      f"{out['tokens']} tokens at {out['tokens_per_s'] or 0:.1f}/s | {seconds:.0f} s", flush=True)
    except ServerStartError as e:
        print(str(e))
        return 1
    finally:
        server.stop()
        shutil.rmtree(home, ignore_errors=True)

    for mode in ("off", "on"):
        rows = [r for r in results["samples"] if r["adapter"] == mode]
        if rows:
            speed = [r["tokens_per_s"] for r in rows if r["tokens_per_s"]]
            print(f"adapter {mode}: mean similarity {sum(r['similarity'] for r in rows) / len(rows):.2f}, "
                  f"identical {sum(r['identical'] for r in rows)} of {len(rows)}, "
                  f"mean speed {sum(speed) / max(1, len(speed)):.1f} tokens/s")
    out_dir = os.path.join(ROOT, "measure", "results")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"adapter_check-{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print("saved", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
