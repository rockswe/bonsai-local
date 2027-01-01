#!/usr/bin/env python3
"""Measurement harness for the bonsai spike.

For one local runtime serving one model, measures:
  speed     - prompt-reading and generation speed, time to first token
  cache     - whether a repeated prompt prefix is skipped, in chat-shaped cases
  decisions - one-token answers with probabilities (smoke test, 40 hand-written items)
  power     - watts, temperature and energy per token (needs `macmon` on PATH)

Usage:
  python3 bench.py ollama   [--model qwen3.5:9b] [--tests speed,cache,decisions,power]
  python3 bench.py llamacpp [--url http://127.0.0.1:8089]

Standard library only. Results are written to results/<runtime>-<timestamp>.json
and a short summary is printed.
"""

import argparse
import datetime
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- HTTP

def post(url, body, timeout=900):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_stream(url, body, timeout=900):
    """Yield (monotonic time, parsed object) per streamed line. Handles NDJSON and SSE."""
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                break
            try:
                yield time.monotonic(), json.loads(line)
            except json.JSONDecodeError:
                continue


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


# --------------------------------------------------------------------------- power

class PowerSampler:
    """Collects `macmon pipe` samples (sudoless power and temperature on Apple Silicon)."""

    def __init__(self, interval_ms=500):
        self.interval_ms = interval_ms
        self.samples = []  # (monotonic time, dict)
        self.proc = None
        self.available = shutil.which("macmon") is not None

    def start(self):
        if not self.available:
            return
        self.proc = subprocess.Popen(
            ["macmon", "pipe", "-i", str(self.interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        threading.Thread(target=self._read, daemon=True).start()
        time.sleep(1.5)  # let the first samples arrive

    def _read(self):
        for line in self.proc.stdout:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            self.samples.append((time.monotonic(), obj))

    def stop(self):
        if self.proc:
            self.proc.terminate()

    @staticmethod
    def mark():
        return time.monotonic()

    def window(self, t0, t1):
        """Mean power and temperature range between two marks."""
        rows = [o for (t, o) in self.samples if t0 <= t <= t1]
        if not rows:
            return None

        def mean(key):
            vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
            return round(sum(vals) / len(vals), 3) if vals else None

        def temps(key):
            vals = [r["temp"][key] for r in rows
                    if isinstance(r.get("temp"), dict) and isinstance(r["temp"].get(key), (int, float))]
            if not vals:
                return None
            return {"start": round(vals[0], 1), "end": round(vals[-1], 1), "max": round(max(vals), 1)}

        def span(fn, scale=1.0, digits=1):
            vals = []
            for r in rows:
                try:
                    v = fn(r)
                except (KeyError, TypeError, ValueError):
                    v = None
                if isinstance(v, (int, float)):
                    vals.append(v / scale)
            if not vals:
                return None
            return {"start": round(vals[0], digits), "end": round(vals[-1], digits), "max": round(max(vals), digits)}

        seconds = t1 - t0
        sys_w = mean("sys_power")
        return {
            "samples": len(rows),
            "seconds": round(seconds, 2),
            "sys_w": sys_w,            # whole machine, as reported by the SMC
            "soc_w": mean("all_power"),  # CPU + GPU + ANE
            "cpu_w": mean("cpu_power"),
            "gpu_w": mean("gpu_power"),
            "energy_j": round(sys_w * seconds, 1) if sys_w is not None else None,
            "cpu_temp_c": temps("cpu_temp_avg"),
            "gpu_temp_c": temps("gpu_temp_avg"),
            "fan_rpm": span(lambda r: max(f.get("rpm") or 0 for f in r["fans"]), digits=0),
            "ram_used_gb": span(lambda r: r["memory"]["ram_usage"], scale=1e9, digits=2),
            "swap_used_gb": span(lambda r: r["memory"]["swap_usage"], scale=1e9, digits=2),
            "mem_pressure_pct": span(lambda r: r["memory"]["pressure_percent"], digits=0),
            "gpu_mem_in_use_gb": span(lambda r: r["gpu_mem_in_use"], scale=1e9, digits=2),
        }


# --------------------------------------------------------------------------- runtimes

class Ollama:
    name = "ollama"

    def __init__(self, url, model, num_ctx):
        self.url, self.model, self.num_ctx = url.rstrip("/"), model, num_ctx

    def info(self):
        out = {"runtime": "ollama", "model": self.model, "num_ctx": self.num_ctx}
        try:
            out["version"] = get(self.url + "/api/version").get("version")
            for m in get(self.url + "/api/tags").get("models", []):
                if m.get("name") == self.model:
                    out["digest"] = m.get("digest", "")[:12]
                    out["size_gb"] = round(m.get("size", 0) / 1e9, 2)
                    out["details"] = m.get("details")
        except Exception as e:  # noqa: BLE001
            out["info_error"] = str(e)
        return out

    def loaded(self):
        try:
            for m in get(self.url + "/api/ps").get("models", []):
                if m.get("name") == self.model:
                    return {
                        "size_gb": round(m.get("size", 0) / 1e9, 2),
                        "size_vram_gb": round(m.get("size_vram", 0) / 1e9, 2),
                        "context_length": m.get("context_length"),
                    }
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)}
        return None

    def complete(self, messages, max_tokens, n_probs=0, temperature=0.0):
        """Always streams, so time to first token is measured."""
        body = {
            "model": self.model, "messages": messages, "stream": True, "think": False,
            "keep_alive": "15m",
            "options": {"num_ctx": self.num_ctx, "num_predict": max_tokens,
                        "temperature": temperature, "seed": 1},
        }
        if n_probs:
            body["logprobs"] = True
            body["top_logprobs"] = n_probs
        t_start = time.monotonic()
        ttft, text, thinking, lp, final = None, [], [], [], {}
        for t, obj in post_stream(self.url + "/api/chat", body):
            if "error" in obj:
                raise RuntimeError(obj["error"])
            msg = obj.get("message") or {}
            if msg.get("thinking"):
                thinking.append(msg["thinking"])
            if msg.get("content"):
                if ttft is None:
                    ttft = (t - t_start) * 1000
                text.append(msg["content"])
            if obj.get("logprobs"):
                lp.extend(obj["logprobs"])
            if obj.get("done"):
                final = obj
        wall = (time.monotonic() - t_start) * 1000
        first_top = None
        if lp:
            first_top = [(e.get("token"), e.get("logprob")) for e in lp[0].get("top_logprobs", [])]
        return {
            "text": "".join(text),
            "thinking_chars": sum(len(x) for x in thinking),
            "prompt_tokens_reported": final.get("prompt_eval_count"),
            "prompt_eval_tokens": None,  # Ollama does not say how many were actually evaluated
            "prompt_ms": _ns_ms(final.get("prompt_eval_duration")),
            "gen_tokens": final.get("eval_count"),
            "gen_ms": _ns_ms(final.get("eval_duration")),
            "load_ms": _ns_ms(final.get("load_duration")),
            "ttft_ms": round(ttft, 1) if ttft is not None else None,
            "wall_ms": round(wall, 1),
            "first_token": lp[0].get("token") if lp else None,
            "first_token_top": first_top,
        }


class LlamaCpp:
    name = "llamacpp"

    def __init__(self, url):
        self.url = url.rstrip("/")

    def info(self):
        out = {"runtime": "llama.cpp"}
        try:
            props = get(self.url + "/props")
            out["model_path"] = os.path.basename(str(props.get("model_path", "")))
            out["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
            out["build"] = props.get("build_info")
            out["total_slots"] = props.get("total_slots")
        except Exception as e:  # noqa: BLE001
            out["info_error"] = str(e)
        return out

    def loaded(self):
        return None

    def render(self, messages):
        r = post(self.url + "/apply-template",
                 {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}})
        return r["prompt"]

    def complete(self, messages, max_tokens, n_probs=0, temperature=0.0):
        prompt = self.render(messages)
        body = {"prompt": prompt, "n_predict": max_tokens, "temperature": temperature, "seed": 1,
                "cache_prompt": True, "stream": True}
        if n_probs:
            body["n_probs"] = n_probs
        t_start = time.monotonic()
        ttft, text, probs, final = None, [], [], {}
        for t, obj in post_stream(self.url + "/completion", body):
            if "error" in obj:
                raise RuntimeError(str(obj["error"]))
            if obj.get("content"):
                if ttft is None:
                    ttft = (t - t_start) * 1000
                text.append(obj["content"])
            if obj.get("completion_probabilities"):
                probs.extend(obj["completion_probabilities"])
            if obj.get("stop"):
                final = obj
        wall = (time.monotonic() - t_start) * 1000
        tm = final.get("timings") or {}
        first_top = None
        if probs:
            first_top = [(e.get("token"), e.get("logprob")) for e in probs[0].get("top_logprobs", [])]
        cached = final.get("tokens_cached")
        return {
            "text": "".join(text),
            "thinking_chars": 0,
            "prompt_tokens_reported": final.get("tokens_evaluated"),
            "prompt_eval_tokens": tm.get("prompt_n"),  # tokens actually read this request
            "prompt_ms": _r(tm.get("prompt_ms")),
            "gen_tokens": tm.get("predicted_n"),
            "gen_ms": _r(tm.get("predicted_ms")),
            "load_ms": None,
            "tokens_cached": cached,
            "ttft_ms": round(ttft, 1) if ttft is not None else None,
            "wall_ms": round(wall, 1),
            "first_token": probs[0].get("token") if probs else None,
            "first_token_top": first_top,
        }


def _ns_ms(v):
    return round(v / 1e6, 1) if isinstance(v, (int, float)) else None


def _r(v):
    return round(v, 1) if isinstance(v, (int, float)) else None


# --------------------------------------------------------------------------- prompts

EXCHANGES = [
    ("I keep losing work when my laptop dies. What is a sane backup routine for one person?",
     "Keep three copies: the working copy, a local external drive, and one off-site copy. Let the "
     "operating system's built-in backup run hourly to the external drive, and use a cloud sync or "
     "an encrypted archive for the off-site copy. Test a restore once a month by pulling back a "
     "random folder, because a backup you have never restored is only a hope. Keep the external "
     "drive unplugged when you travel so one theft does not take both copies."),
    ("My sourdough starter smells like nail polish remover. Is it dead?",
     "It is hungry, not dead. That sharp smell is acetone-like compounds that show up when the "
     "yeast has run out of food. Discard all but a tablespoon, feed it equal weights of flour and "
     "water, and keep it somewhere around 24 degrees. Feed it twice a day for three days and the "
     "smell should turn yoghurt-like. If it grows pink or orange streaks, throw it out and start "
     "again, since that is contamination rather than hunger."),
    ("How do I stop my shell history from being a mess across terminal tabs?",
     "Turn on shared, incrementally appended history so every tab writes as it goes instead of at "
     "exit. Raise the history size to a few hundred thousand lines, ignore duplicates and commands "
     "that start with a space, and add timestamps. Then bind a fuzzy finder to the reverse-search "
     "key so you search by fragments rather than scrolling. The space prefix is handy for anything "
     "with a secret in it."),
    ("What is a reasonable way to learn the fretboard on guitar?",
     "Learn the natural notes on the two lowest strings first, since most chord shapes are named "
     "from them. Then use octave shapes to find the same note elsewhere: two strings up and two "
     "frets up from the low strings. Spend five minutes a day calling out a random note and finding "
     "it on every string against a slow metronome. After a few weeks add the notes with sharps, "
     "which are just the gaps you already know."),
    ("Our team's pull requests sit unreviewed for days. Any practical fix?",
     "Make small pull requests the norm, since review time grows faster than size. Agree on a "
     "response window, such as a first look within one working day, and rotate a daily reviewer so "
     "it is someone's job rather than everyone's guilt. Use draft status for early feedback and a "
     "short description template that says what changed, why, and how it was tested. Track the age "
     "of the oldest open request and talk about it in standup."),
    ("I get knee pain when I cycle longer than an hour. What should I check first?",
     "Check saddle height first: at the bottom of the pedal stroke your knee should be slightly "
     "bent, not locked and not deeply folded. Pain at the front of the knee usually means the "
     "saddle is too low or too far forward, while pain behind it suggests too high. Then look at "
     "cleat rotation so your foot points the way it naturally does. Use an easier gear and a faster "
     "cadence, and see a physiotherapist if it lasts beyond two weeks."),
    ("What is the difference between a mutex and a semaphore, in plain terms?",
     "A mutex is a single key to a single room: whoever holds it is the only one inside, and the "
     "same holder must give it back. A semaphore is a counter of free seats: up to that many may "
     "enter, and anyone may signal that a seat is free. Use a mutex to protect one piece of shared "
     "state, and a semaphore to limit how many things happen at once, such as at most eight "
     "downloads in parallel."),
    ("How should I plan meals for a week without wasting food?",
     "Pick three dinners that share ingredients, cook double of two of them, and leave one night "
     "open for leftovers. Shop from a list built off those dishes, buy vegetables that keep, like "
     "cabbage, carrots and onions, and use the fragile ones early in the week. Freeze bread and "
     "cooked rice in portions. On the last day make a soup or a fried rice from whatever is left "
     "before you shop again."),
]


def history(repeats=1):
    msgs = []
    for k in range(repeats):
        for i, (u, a) in enumerate(EXCHANGES):
            tag = "" if repeats == 1 else f" (thread {k + 1}.{i + 1})"
            msgs.append({"role": "user", "content": u + tag})
            msgs.append({"role": "assistant", "content": a})
    return msgs


def system(nonce, extra=""):
    text = f"[session {nonce}] You are a helpful assistant running on the user's own computer. Be concise."
    return {"role": "system", "content": text + extra}


NOTES_A = (
    "Notes from earlier conversations (may be irrelevant):\n"
    "- The user keeps a weekly off-site backup on an encrypted drive at a friend's flat.\n"
    "- The user's sourdough starter is called Clint and lives on top of the fridge.\n"
    "- The user rides a steel touring bike and had a bike fit two years ago.\n"
    "- The user prefers answers with concrete steps and no preamble.\n"
    "- The user's team has five engineers and reviews code in the mornings.\n"
)
NOTES_B = (
    "Notes from earlier conversations (may be irrelevant):\n"
    "- The user is learning guitar on a second-hand classical with nylon strings.\n"
    "- The user cooks for two and shops on Saturdays at the market.\n"
    "- The user works mostly in a terminal multiplexer with four panes.\n"
    "- The user's laptop was replaced last spring after a spill.\n"
    "- The user wants to cut the food budget by a fifth this quarter.\n"
)


# --------------------------------------------------------------------------- tests

def test_speed(rt, power):
    out = {"chat": [], "long": []}
    for _ in range(3):
        msgs = [system(uuid.uuid4().hex[:8])] + history(1) + [{
            "role": "user",
            "content": "Summarize in about 200 words what we covered about backups, shell history "
                       "and code review, and what I should do first."}]
        t0 = power.mark()
        r = rt.complete(msgs, max_tokens=256)
        r["power"] = power.window(t0, power.mark())
        out["chat"].append(r)
    for _ in range(2):
        msgs = [system(uuid.uuid4().hex[:8])] + history(6) + [{
            "role": "user", "content": "In two sentences, what was the advice about knee pain?"}]
        t0 = power.mark()
        r = rt.complete(msgs, max_tokens=64)
        r["power"] = power.window(t0, power.mark())
        out["long"].append(r)
    return out


def test_cache(rt):
    """Chat-shaped prefix reuse. Each step reports how much of the prompt had to be re-read."""
    nonce = uuid.uuid4().hex[:8]
    sys_plain = system(nonce)
    hist = history(1)
    u1 = {"role": "user", "content": "In one sentence, what did we say about backups?"}
    steps = {}

    a = rt.complete([sys_plain] + hist + [u1], max_tokens=24)
    steps["1_first_request"] = a
    r1 = {"role": "assistant", "content": a["text"]}
    u2 = {"role": "user", "content": "And in one sentence, what about the sourdough?"}

    b = rt.complete([sys_plain] + hist + [u1, r1, u2], max_tokens=24)
    steps["2_next_turn_appended"] = b

    sys_notes = system(nonce, "\n\n" + NOTES_A)
    steps["3_notes_inserted_at_top"] = rt.complete([sys_notes] + hist + [u1, r1, u2], max_tokens=24)

    # put the cache back into the plain state before the next comparison (not reported)
    rt.complete([sys_plain] + hist + [u1, r1, u2], max_tokens=24)

    u2_notes = {"role": "user", "content": NOTES_A + "\n" + u2["content"]}
    d = rt.complete([sys_plain] + hist + [u1, r1, u2_notes], max_tokens=24)
    steps["4_notes_inside_last_message"] = d

    # next turn: the old notes are dropped from the previous message, new notes ride on the new one
    r2 = {"role": "assistant", "content": d["text"]}
    u3_notes = {"role": "user", "content": NOTES_B + "\nAnd the guitar advice, in one sentence?"}
    steps["5_following_turn_notes_moved"] = rt.complete(
        [sys_plain] + hist + [u1, r1, u2, r2, u3_notes], max_tokens=24)
    return steps


def _norm(tok):
    return (tok or "").strip().strip('."\':*()').lower()


def test_decisions(rt, power, n_probs=20):
    with open(os.path.join(HERE, "decision_items.json")) as f:
        spec = json.load(f)
    out = {}
    for kind in ("relevance", "label"):
        s = spec[kind]
        rows = []
        t0 = power.mark()
        for it in s["items"]:
            msgs = [{"role": "system", "content": s["system"]},
                    {"role": "user", "content": s["template"].format(**{k: v for k, v in it.items() if k != "gold"})}]
            r = rt.complete(msgs, max_tokens=2, n_probs=n_probs)
            mass = {o: 0.0 for o in s["options"]}
            for tok, lp in (r.get("first_token_top") or []):
                o = _norm(tok)
                if o in mass and isinstance(lp, (int, float)):
                    mass[o] += math.exp(lp)
            valid = sum(mass.values())
            picked = max(mass, key=mass.get) if valid > 0 else None
            generated = _norm(r.get("first_token") if r.get("first_token") is not None else r["text"])
            rows.append({
                "gold": it["gold"],
                "generated": generated,
                "generated_is_option": generated in mass,
                "picked_by_probability": picked,
                "correct_generated": generated == it["gold"],
                "correct_by_probability": picked == it["gold"],
                "p_gold": round(mass.get(it["gold"], 0.0), 4),
                "p_options_total": round(valid, 4),
                "text": r["text"], "thinking_chars": r.get("thinking_chars"),
                "prompt_tokens_reported": r.get("prompt_tokens_reported"),
                "prompt_eval_tokens": r.get("prompt_eval_tokens"),
                "prompt_ms": r.get("prompt_ms"), "wall_ms": r.get("wall_ms"),
            })
        pw = power.window(t0, power.mark())
        n = len(rows)
        out[kind] = {
            "n": n,
            "generated_is_option": sum(x["generated_is_option"] for x in rows),
            "correct_generated": sum(x["correct_generated"] for x in rows),
            "correct_by_probability": sum(x["correct_by_probability"] for x in rows),
            "mean_p_gold": round(statistics.mean(x["p_gold"] for x in rows), 3),
            "mean_p_options_total": round(statistics.mean(x["p_options_total"] for x in rows), 3),
            "median_wall_ms": round(statistics.median(x["wall_ms"] for x in rows), 1),
            "mean_wall_ms": round(statistics.mean(x["wall_ms"] for x in rows), 1),
            "power": pw,
            "energy_j_per_decision": round(pw["energy_j"] / n, 2) if pw and pw.get("energy_j") else None,
            "rows": rows,
        }
    return out


def test_power(rt, power, load_seconds=100, idle_seconds=20, cool_seconds=45):
    i0 = power.mark()
    time.sleep(idle_seconds)
    i1 = power.mark()
    gen_tokens, gen_ms, runs = 0, 0.0, 0
    t0 = power.mark()
    while time.monotonic() - t0 < load_seconds:
        msgs = [system(uuid.uuid4().hex[:8]), {
            "role": "user",
            "content": "Write a long, detailed guide to maintaining a bicycle at home: cleaning, "
                       "brakes, gears, tyres, bearings and storage. Go section by section and do "
                       "not stop early."}]
        r = rt.complete(msgs, max_tokens=600, temperature=0.7)
        gen_tokens += r.get("gen_tokens") or 0
        gen_ms += r.get("gen_ms") or 0.0
        runs += 1
    t1 = power.mark()
    time.sleep(cool_seconds)
    t2 = power.mark()
    idle, load, cool = power.window(i0, i1), power.window(t0, t1), power.window(t1, t2)
    out = {"idle": idle, "load": load, "cooldown": cool, "runs": runs,
           "gen_tokens": gen_tokens, "gen_seconds": round(gen_ms / 1000, 1)}
    if load and load.get("energy_j") and gen_tokens:
        out["tokens_per_second_wall"] = round(gen_tokens / load["seconds"], 1)
        out["joules_per_token_gross"] = round(load["energy_j"] / gen_tokens, 2)
        if idle and idle.get("sys_w") is not None:
            net = (load["sys_w"] - idle["sys_w"]) * load["seconds"]
            out["joules_per_token_above_idle"] = round(net / gen_tokens, 2)
    return out


# --------------------------------------------------------------------------- summary

def _rate(tokens, ms):
    return round(tokens / (ms / 1000), 1) if tokens and ms else None


def summarize(res):
    lines = []
    sp = res.get("speed")
    if sp:
        for shape in ("chat", "long"):
            runs = sp[shape]
            ptoks = [r.get("prompt_eval_tokens") or r.get("prompt_tokens_reported") for r in runs]
            pre = [_rate(p, r.get("prompt_ms")) for p, r in zip(ptoks, runs)]
            gen = [_rate(r.get("gen_tokens"), r.get("gen_ms")) for r in runs]
            ttft = [r.get("ttft_ms") for r in runs]
            ej = [r["power"]["energy_j"] for r in runs if r.get("power") and r["power"].get("energy_j")]
            lines.append(
                f"speed/{shape}: prompt {_med(ptoks)} tok | read {_med(pre)} tok/s | "
                f"generate {_med(gen)} tok/s ({_med([r.get('gen_tokens') for r in runs])} tok) | "
                f"first token {_med(ttft)} ms | energy {_med(ej)} J per request")
    ca = res.get("cache")
    if ca:
        for k, r in ca.items():
            lines.append(
                f"cache/{k}: prompt {r.get('prompt_tokens_reported')} tok | re-read "
                f"{r.get('prompt_eval_tokens')} tok | read time {r.get('prompt_ms')} ms | "
                f"first token {r.get('ttft_ms')} ms")
    de = res.get("decisions")
    if de:
        for k, d in de.items():
            lines.append(
                f"decisions/{k}: n={d['n']} | first token is an option {d['generated_is_option']} | "
                f"correct {d['correct_generated']} (by probability {d['correct_by_probability']}) | "
                f"mean p(gold) {d['mean_p_gold']} | p on options {d['mean_p_options_total']} | "
                f"median {d['median_wall_ms']} ms | {d['energy_j_per_decision']} J each")
    po = res.get("power")
    if po:
        for k in ("idle", "load", "cooldown"):
            w = po.get(k)
            if w:
                lines.append(
                    f"power/{k}: {w['seconds']} s | system {w['sys_w']} W | cpu {w['cpu_w']} W | "
                    f"gpu {w['gpu_w']} W | cpu temp {w['cpu_temp_c']} | gpu temp {w['gpu_temp_c']} | "
                    f"fan rpm {w.get('fan_rpm')} | ram GB {w.get('ram_used_gb')} | "
                    f"swap GB {w.get('swap_used_gb')} | pressure % {w.get('mem_pressure_pct')}")
        lines.append(
            f"power/sustained: {po.get('gen_tokens')} tokens | {po.get('tokens_per_second_wall')} tok/s "
            f"wall | {po.get('joules_per_token_gross')} J/token gross | "
            f"{po.get('joules_per_token_above_idle')} J/token above idle")
    return lines


def _med(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return round(statistics.median(vals), 1) if vals else None


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runtime", choices=["ollama", "llamacpp"])
    ap.add_argument("--url", default=None)
    ap.add_argument("--model", default="qwen3.5:9b", help="Ollama model tag")
    ap.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window")
    ap.add_argument("--tests", default="speed,cache,decisions,power")
    ap.add_argument("--label", default="", help="suffix for the results file, e.g. lowpower")
    ap.add_argument("--load-seconds", type=int, default=100)
    args = ap.parse_args()

    if args.runtime == "ollama":
        rt = Ollama(args.url or "http://127.0.0.1:11434", args.model, args.num_ctx)
    else:
        rt = LlamaCpp(args.url or "http://127.0.0.1:8089")

    tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    power = PowerSampler()
    power.start()
    res = {"when": datetime.datetime.now().isoformat(timespec="seconds"),
           "label": args.label, "runtime": rt.info(), "power_sampler": power.available}
    try:
        # warm-up: loads the model and fills nothing we later rely on
        warm = rt.complete([system(uuid.uuid4().hex[:8]), {"role": "user", "content": "Say ok."}], max_tokens=4)
        res["warmup"] = {k: warm.get(k) for k in ("load_ms", "wall_ms", "text", "thinking_chars")}
        res["loaded"] = rt.loaded()
        if "speed" in tests:
            res["speed"] = test_speed(rt, power)
        if "cache" in tests:
            res["cache"] = test_cache(rt)
        if "decisions" in tests:
            res["decisions"] = test_decisions(rt, power)
        if "power" in tests:
            res["power"] = test_power(rt, power, load_seconds=args.load_seconds)
    finally:
        power.stop()

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{rt.name}-{stamp}{('-' + args.label) if args.label else ''}.json"
    path = os.path.join(HERE, "results", name)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"results: {path}")
    print(json.dumps({k: res[k] for k in ("runtime", "warmup", "loaded") if k in res}, indent=1))
    for line in summarize(res):
        print(line)


if __name__ == "__main__":
    main()
