"""Training track on Modal: the paper's harness and its LooGLE-v2 evaluation, pointed at a small model.

Everything runs in Modal containers: the model server (vLLM), the paper's RLM harness, and the
model-written code the harness executes. Nothing here runs model-written code on this machine.

Always select the dedicated Modal profile. From the project folder:

  export MODAL_PROFILE=pocket
  uvx modal run train/modal_app.py::fetch --what model                      # weights onto a volume, once
  uvx modal run train/modal_app.py::fetch --what model --repo Qwen/Qwen3.5-0.8B
  uvx modal run train/modal_app.py::fetch --what data                       # LooGLE-v2 documents, once
  uvx modal run train/modal_app.py::smoke                                   # plumbing test: tiny model, small GPU
  uvx modal run --detach train/modal_app.py::loogle --run baseline-w262-s54 \
      --indices "$(python3 train/cohort.py 0.25)"                           # untrained 9B on a 54-item sample
  uvx modal volume get rlm9b-results baseline-w262-s54 train/results/       # bring the results home
  uvx modal run train/modal_app.py::sft_trial                               # training code path, tiny model
  uvx modal run --detach train/modal_app.py::sft --run sft-loogle-a         # the adapter, then a merged copy
  python3 train/report.py train/results/<run> [train/results/<other run>]   # scores, and a paired comparison

Options added later (each is off unless given, so the commands above do what they always did):

  --feedback                on loogle / loogle_gguf: a reply that ran no code is answered with the harness's
                            "No REPL output: ..." message (the paper's Section 4 setting)
  --history keep-think      on sft: train with every past reply written exactly as generated, the layout
                            bonsai/prompt.py writes on the Mac. The adapter gets a note file that says so, and
                            the merged copy's chat template is changed to match. On loogle / loogle_gguf:
                            serve with that layout whatever the model's files say (to try an older adapter with it)
  --handover 3000           on sft: add that many of the paper's hand-over examples to the LooGLE ones
  ::chains                  the paper's gated-chain test (unlock, handoff) on LooGLE items the model solves alone

This project's own loop (bonsai/rlm.py, what `bonsai ask` runs on the Mac) also runs here, with the Mac's
4-bit file, adapter and slot size. Its box is a process of the rented container (train/cloudbox.py):

  uvx modal run train/modal_app.py::loop_check                              # a few minutes: is everything it needs there
  uvx modal run --detach train/modal_app.py::folder_questions --run folder-a          # measure/ask_set.py
  uvx modal run --detach train/modal_app.py::benchmark_items --run items-a --indices 965,577     # measure/box_check.py
  uvx modal volume get rlm9b-results folder-a/ask_set.json measure/results/

Runs are resumable: a rerun with the same name and settings skips items that already have a result.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import modal

app = modal.App("rlm9b")

HARNESS = "/root/harness-cg"                 # the paper's repository, copied into the image
HARNESS_PY = "/opt/harness/bin/python"       # its own Python environment, apart from the model server's
DRIVER = f"{HARNESS}/environments/synthetic/loogle_v2/tools/strategy_lab.py"
MODELS_DIR = "/models"
RESULTS_DIR = "/results"
PORT = 8000

# How long one block of model-written code may run in the harness's REPL: interrupted after the first
# value, the worker killed after the second. The harness defaults are 600 and 1200 seconds; a block that
# hangs (a runaway loop or regex) then keeps a rented GPU idle for up to 20 minutes. Same for every run.
CODE_LIMITS = {"RLM_TRAIN_EXEC_TIMEOUT_S": "180", "RLM_TRAIN_REPL_REQUEST_TIMEOUT_S": "360"}
# Wall-clock limit for one benchmark item (the driver's own default). The first full runs used 3600: one
# item whose code hit the block limit on every turn then kept an idle GPU waiting for ten minutes.
ITEM_SECONDS = 1200

models = modal.Volume.from_name("rlm9b-models", create_if_missing=True)
results = modal.Volume.from_name("rlm9b-results", create_if_missing=True)
VOLUMES = {MODELS_DIR: models, RESULTS_DIR: results}

LOCAL_HARNESS = Path(__file__).resolve().parent.parent / "harness-cg"

def with_harness(base: modal.Image) -> modal.Image:
    """Add the paper's harness to an image, in its own Python environment so its pins cannot clash with
    the model server's. verifiers 0.1.15.dev7 is the version the paper's code was written against."""
    base = base.pip_install("uv").run_commands(
        "uv venv /opt/harness --python 3.12",
        f"uv pip install --python {HARNESS_PY} 'verifiers==0.1.15.dev7' 'rlms==0.1.3' 'aiohttp>=3.9' "
        "'datasets>=4.0' 'huggingface-hub>=0.20' hf_transfer",
    )
    if not modal.is_local():
        # inside a container the image already exists; the local folder below is not there to describe
        return base
    return (
        base.add_local_dir(str(LOCAL_HARNESS), HARNESS, copy=True,
                           ignore=[".git", "media", "**/__pycache__", "**/*.png", "**/node_modules"])
        .run_commands(
            f"uv pip install --python {HARNESS_PY} --no-deps -e {HARNESS} "
            f"-e {HARNESS}/environments/synthetic/synth_common "
            f"-e {HARNESS}/environments/synthetic/loogle_v2 "
            f"-e {HARNESS}/environments/real/loogle_v2",
            # fail the build here, not on a paid GPU, if the harness does not import
            f"{HARNESS_PY} -c 'import rlm_train, synth_common, loogle_v2_real.env, verifiers, rlm; "
            "print(\"harness imports ok, verifiers\", verifiers.__version__)'",
        )
        .env({"HF_HOME": f"{MODELS_DIR}/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    )


# the model server used for full-precision runs: vLLM
image = with_harness(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("vllm==0.34.0", "huggingface_hub", "hf_transfer")
)

# llama.cpp's own GPU server image, for running the same 4-bit model file the Mac uses
llama_image = with_harness(
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12").entrypoint([])
)


def with_own_code(base: modal.Image) -> modal.Image:
    """Add this project's two small modules that training and evaluation share with the Mac. They are read
    from this machine when a run starts, so changing them rebuilds nothing. This must be an image's last step."""
    if not modal.is_local():
        return base
    here = Path(__file__).resolve().parent
    return (base.add_local_file(str(here / "sftdata.py"), "/root/sftdata.py")
            .add_local_file(str(here.parent / "bonsai" / "prompt.py"), "/root/bonsai_prompt.py"))


eval_image = with_own_code(image)
llama_eval_image = with_own_code(llama_image)


# --------------------------------------------------------------------------- one-off downloads

@app.function(image=image, volumes=VOLUMES, timeout=3600, cpu=4, memory=8192)
def fetch(what: str = "model", repo: str = "Qwen/Qwen3.5-9B"):
    """Put model weights or the benchmark documents on the volume, so GPU time is not spent downloading."""
    if what == "model":
        from huggingface_hub import snapshot_download
        target = f"{MODELS_DIR}/{repo.split('/')[-1]}"
        snapshot_download(repo_id=repo, local_dir=target)
        size = sum(f.stat().st_size for f in Path(target).rglob("*") if f.is_file())
        print(f"{repo} -> {target}: {size / 1e9:.1f} GB")
    elif what == "data":
        code = ("from datasets import load_dataset; d = load_dataset('MuLabPKU/LooGLE-v2', split='test'); "
                "print('LooGLE-v2 test rows:', len(d))")
        subprocess.run([HARNESS_PY, "-c", code], check=True)
    elif what == "gguf":
        # the same 4-bit file the Mac runs (repo and file as arguments: --repo <repo>:<file>)
        from huggingface_hub import hf_hub_download
        repo_id, _, filename = repo.partition(":")
        path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=f"{MODELS_DIR}/gguf")
        print(f"{repo} -> {path}: {os.path.getsize(path) / 1e9:.2f} GB")
    else:
        raise ValueError("what must be 'model', 'data' or 'gguf'")
    models.commit()


@app.function(image=image, volumes=VOLUMES, timeout=1800, cpu=2, memory=8192)
def export_items(indices: str):
    """Write benchmark items to the results volume as items/<number>.json: the question as the harness words
    it, the document, and the expected answer. Used to run the same questions on the Mac.

      uvx modal run train/modal_app.py::export_items --indices 965,577
      uvx modal volume get rlm9b-results items ~/.cache/pocket-rlm/
    """
    code = r"""
import json, os, sys
from loogle_v2_real.env import _build_dataset
wanted = [int(x) for x in sys.argv[1].split(",")]
ds = _build_dataset(indices=wanted, source=None, task=None, answer_type=None, num_examples=-1, seed=None,
                    max_context_chars=None, min_context_tokens=None, max_context_tokens=None)
assert len(ds) == len(wanted), (len(ds), len(wanted))
os.makedirs("/results/items", exist_ok=True)
for idx, row in zip(wanted, ds):
    info = json.loads(row["info"])
    info["idx"] = idx
    with open(f"/results/items/{idx}.json", "w") as f:
        json.dump(info, f)
    print(idx, info["loogle_source"], "|", info["loogle_task"], "|", info["answer_type"], "|",
          len(info["context"]), "chars")
"""
    subprocess.run([HARNESS_PY, "-c", code, indices], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    results.commit()


# --------------------------------------------------------------------------- serving and running

def start_server(model_dir: str, served_name: str, log_path: str, max_len: int,
                 adapters: dict[str, str] | None = None, timeout_s: int = 1200,
                 chat_template: str | None = None) -> subprocess.Popen:
    """Start vLLM on this container's GPU and wait until it answers. `chat_template`: a template file to use
    in place of the one in the model's folder."""
    cmd = ["python", "-m", "vllm.entrypoints.openai.api_server",
           "--model", model_dir, "--served-model-name", served_name,
           "--port", str(PORT), "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.92"]
    if adapters:
        cmd += ["--enable-lora", "--lora-modules", *[f"{name}={path}" for name, path in adapters.items()]]
    if chat_template:
        cmd += ["--chat-template", chat_template]
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    wait_until_ready(proc, log_path, timeout_s)
    return proc


def layout_for_server(history: str, own_template: str, note: dict, out_dir: str) -> tuple[str, str | None]:
    """(the layout the server is to write past replies in, a template file to start it with or None).

    history: "auto" follows the note written when the adapter was trained, or failing that whatever the
    model's own template does; "template" or "keep-think" asks for that layout whatever the files say.
    """
    import sftdata

    own = sftdata.layout_of(own_template)
    wanted = (note.get("history") or own) if history == "auto" else history
    if wanted not in sftdata.HISTORY_LAYOUTS:
        raise ValueError(f"history must be auto or one of {sftdata.HISTORY_LAYOUTS}, not {wanted!r}")
    if wanted == own:
        return wanted, None
    path = f"{out_dir}/chat_template.{wanted}.jinja"
    Path(path).write_text(sftdata.chat_template_for(wanted, own_template))
    return wanted, path


LAYOUT_PROBE = [{"role": "system", "content": "Rules.\n"}, {"role": "user", "content": "A question?"},
                {"role": "assistant", "content": "A first reply."}, {"role": "user", "content": "REPL output:\n\n5\n"},
                {"role": "user", "content": "Turn 2/12:"}]


def expected_probe_text(layout: str) -> str:
    """What the probe conversation must look like as prompt text in each layout."""
    import bonsai_prompt as P

    if layout == "keep-think":
        return P.conversation(LAYOUT_PROBE)
    return (P.system_piece("Rules.") + P.plain_user_piece("A question?")
            + P.assistant_piece("A first reply.", keep_think_block=False) + P.plain_user_piece("REPL output:\n\n5")
            + P.plain_user_piece("Turn 2/12:") + P.generation_prompt(False))


def check_layout(served_name: str, layout: str, llama: bool) -> str:
    """Ask the running server to write a small conversation as prompt text, and compare it with the layout
    this run is meant to use. A server that writes the other layout stops the run here, before any item is
    paid for. Returns "confirmed", or why the check could not be made."""
    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())

    kwargs = {"chat_template_kwargs": {"enable_thinking": False}}
    try:
        if llama:
            got = post("/apply-template", {"messages": LAYOUT_PROBE, **kwargs})["prompt"]
        else:
            tokens = post("/tokenize", {"model": served_name, "messages": LAYOUT_PROBE, "add_generation_prompt": True,
                                        "add_special_tokens": False, **kwargs})["tokens"]
            got = post("/detokenize", {"model": served_name, "tokens": tokens})["prompt"]
    except Exception as e:  # noqa: BLE001 - a server without these endpoints: say so and go on
        return f"not checked ({type(e).__name__}: {str(e)[:120]})"
    want = expected_probe_text(layout)
    if got == want:
        return "confirmed"
    other = "keep-think" if layout == "template" else "template"
    if got == expected_probe_text(other):
        raise RuntimeError(f"this run is meant to write past replies the {layout!r} way, but the server writes them "
                           f"the {other!r} way. Nothing was evaluated.")
    print(f"layout check: the server's text matched neither layout.\n  wanted: {want!r}\n  got:    {got!r}")
    return "not confirmed (the server's text matched neither layout; see the log)"


def check_thinking_off(served_name: str) -> None:
    """One direct request, to confirm the server honours the thinking-off switch the harness sends."""
    body = {"model": served_name, "max_tokens": 40, "temperature": 0,
            "messages": [{"role": "user", "content": "What is 17 plus 26? Answer with the number only."}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        msg = json.loads(r.read())["choices"][0]["message"]
    print("thinking-off check:", repr(msg.get("content")), "| reasoning:", repr((msg.get("reasoning_content") or "")[:60]))


def run_loogle(served_name: str, out_dir: str, per_kind: int, indices: str, concurrency: int,
               max_turns: int, max_tokens: int, item_timeout: int, feedback: bool = False) -> dict:
    """Run the paper's LooGLE-v2 driver against the local server. Settings follow its evaluation README.

    feedback: the harness answers a reply that ran no code with its "No REPL output: ..." message
    (RLM_TRAIN_CODE_BLOCK_FEEDBACK=1, the setting of the paper's Section 4 runs). Off, the next message is
    just the turn prompt, as in every run made before this option existed.
    """
    cmd = [HARNESS_PY, DRIVER, "--arm", "root", "--model", served_name,
           "--base-url", f"http://127.0.0.1:{PORT}/v1", "--out", out_dir,
           "--max-turns", str(max_turns), "--max-tokens", str(max_tokens), "--temperature", "0.2",
           "--concurrency", str(concurrency), "--timeout", str(item_timeout), "--request-timeout", "3600"]
    if indices:
        cmd += ["--indices", indices]
    elif per_kind:
        cmd += ["--per-kind", str(per_kind)]
    subprocess.run(cmd, cwd=HARNESS, check=False,
                   env={**os.environ, **CODE_LIMITS, "RLM_TRAIN_CODE_BLOCK_FEEDBACK": "1" if feedback else "0"})
    summary = Path(out_dir) / "summary.json"
    return json.loads(summary.read_text()) if summary.exists() else {}


def wait_until_ready(proc: subprocess.Popen, log_path: str, timeout_s: int, port: int = PORT) -> None:
    started = time.monotonic()
    while time.monotonic() - started < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError("the model server exited while starting:\n" + "".join(open(log_path).readlines()[-40:]))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    print(f"model server ready after {time.monotonic() - started:.0f} s")
                    return
        except OSError:
            pass
        time.sleep(3)
    proc.kill()
    raise RuntimeError(f"the model server was not ready after {timeout_s} s; see {log_path}")


def start_message_cleaner(listen_port: int, upstream_port: int) -> None:
    """A relay in front of llama.cpp's server that removes null fields from chat messages.

    The harness sends the model's earlier replies back with fields such as reasoning_content set to
    null. vLLM accepts that; llama.cpp's server answers "type must be string, but is null".
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Relay(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def _forward(self, body: bytes | None) -> None:
            req = urllib.request.Request(f"http://127.0.0.1:{upstream_port}{self.path}", data=body,
                                         method=self.command, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    status, data = r.status, r.read()
            except urllib.error.HTTPError as e:
                status, data = e.code, e.read()
            except OSError as e:
                status, data = 502, json.dumps({"error": {"message": f"relay: {e}"}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - name fixed by the base class
            self._forward(None)

        def do_POST(self) -> None:  # noqa: N802
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            try:
                body = json.loads(raw)
                for message in body.get("messages") or []:
                    for key in [k for k, v in message.items() if v is None]:
                        if key == "content":
                            message[key] = ""
                        else:
                            del message[key]
                raw = json.dumps(body).encode()
            except (ValueError, AttributeError):
                pass      # not a chat request; pass it through untouched
            self._forward(raw)

    relay = ThreadingHTTPServer(("127.0.0.1", listen_port), Relay)
    relay.daemon_threads = True
    threading.Thread(target=relay.serve_forever, daemon=True).start()


def start_llama(gguf: str, adapter: str, log_path: str, slots: int, slot_tokens: int,
                chat_template: str | None = None) -> subprocess.Popen:
    """Start llama.cpp's server on this container's GPU with the 4-bit file, and an adapter if given.
    `chat_template`: a template file to use in place of the one stored in the model file."""
    inner = PORT + 1
    cmd = ["/app/llama-server", "-m", gguf, "-c", str(slots * slot_tokens), "-np", str(slots), "-ngl", "99",
           "--host", "127.0.0.1", "--port", str(inner), "--jinja", "--no-webui"]
    if adapter:
        cmd += ["--lora", adapter]
    if chat_template:
        cmd += ["--chat-template-file", chat_template]
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    wait_until_ready(proc, log_path, 900, port=inner)
    start_message_cleaner(PORT, inner)
    return proc


def read_note(path: str) -> dict:
    """A note file written at training time ({} if there is none)."""
    try:
        note = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return note if isinstance(note, dict) else {}


# What every run made before these two settings existed used; its record does not name them.
SETTINGS_BEFORE = {"history": "template", "feedback": False}


def same_settings_as_before(out_dir: str, settings: dict) -> None:
    """A run name stands for one group of settings. Refuse to add results made with other settings to it."""
    path = Path(out_dir, "run_info.jsonl")
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        try:
            before = json.loads(line)
        except ValueError:
            continue                               # a line cut short when a run was killed
        if before.get("no_items_run"):
            continue                               # that run stopped before it evaluated anything
        for key, value in settings.items():
            was = before.get(key, SETTINGS_BEFORE.get(key, value))
            if was != value:
                raise ValueError(f"the run name {Path(out_dir).name!r} already holds results made with {key} = "
                                 f"{was!r}; this run has {key} = {value!r}. Give this run another name.")


@dataclass
class Serving:
    """How to serve one model: what evaluate needs to know before and when it starts the server."""
    own_template: Callable[[], str]                              # the chat template the server uses if given none
    start: Callable[[str, str | None], subprocess.Popen]         # (log path, template file or None) -> the server
    note: dict = field(default_factory=dict)                     # the note written when the model or adapter was trained
    llama: bool = False
    facts: dict = field(default_factory=dict)                    # for the run's record


def vllm_serving(model: str, max_len: int) -> Serving:
    """A model folder on the volume, at full precision, with vLLM."""
    import sftdata

    model_dir = f"{MODELS_DIR}/{model}"
    return Serving(own_template=lambda: sftdata.read_chat_template(model_dir),
                   start=lambda log, template: start_server(model_dir, model.lower(), log, max_len, chat_template=template),
                   note=read_note(f"{model_dir}/bonsai_note.json"))


def evaluate(model: str, run: str, per_kind: int, indices: str, concurrency: int, max_len: int,
             max_turns: int = 12, max_tokens: int = 6000, item_timeout: int = 2400, serving: Serving | None = None,
             history: str = "auto", feedback: bool = False, work=None, settings: dict | None = None) -> dict:
    """Serve a model, run the benchmark against it, save everything under the run's name.

    serving: how to serve it; the default is `model` with vLLM. history: see layout_for_server. feedback: see
    run_loogle. work: a function (served name, out_dir) -> summary to run in place of the LooGLE driver.
    settings: more settings that this run name stands for (recorded, and checked against earlier runs).
    """
    out_dir = f"{RESULTS_DIR}/{run}"
    os.makedirs(out_dir, exist_ok=True)
    served = model.lower()
    serving = serving or vllm_serving(model, max_len)
    layout, template_file = layout_for_server(history, serving.own_template(), serving.note, out_dir)
    stands_for = {"history": layout, "feedback": feedback, **(settings or {})}
    same_settings_as_before(out_dir, stands_for)
    server = None
    finished = threading.Event()

    def save_as_we_go() -> None:
        # finished items reach the volume every minute, so a run that is stopped early can be resumed
        while not finished.wait(60):
            try:
                results.commit()
            except Exception as e:  # noqa: BLE001 - a failed save must not end the run
                print("could not save results yet:", e)

    began = time.monotonic()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu)
    # no_items_run stays in the record if the run ends before the first item: such a record binds nothing
    info = {"model": model, "gpu": gpu, "max_model_len": max_len, "concurrency": concurrency, **CODE_LIMITS,
            **serving.facts, **stands_for, "no_items_run": True}
    try:
        server = serving.start(f"{out_dir}/server.log", template_file)
        info["startup_s"] = round(time.monotonic() - began)
        check_thinking_off(served)
        info["layout_check"] = check_layout(served, layout, serving.llama)
        print(f"past replies are written the {layout!r} way ({info['layout_check']}); "
              f"the message after a reply without code is {'on' if feedback else 'off'}")
        del info["no_items_run"]
        threading.Thread(target=save_as_we_go, daemon=True).start()
        started = time.monotonic()
        if work is None:
            summary = run_loogle(served, out_dir, per_kind, indices, concurrency, max_turns, max_tokens, item_timeout,
                                 feedback)
        else:
            summary = work(served, out_dir)
        info["evaluation_s"] = round(time.monotonic() - started)
        print(f"evaluation took {info['evaluation_s'] / 60:.1f} min")
        print(json.dumps(summary.get("all", summary), indent=1))
        return summary
    finally:
        finished.set()
        if server:
            server.terminate()
        info["total_s"] = round(time.monotonic() - began)
        # appended, not overwritten: a resumed run adds a line
        with open(f"{out_dir}/run_info.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")
        results.commit()


@app.function(image=eval_image, volumes=VOLUMES, gpu=["L4", "A10", "L40S"], timeout=1800, cpu=4, memory=16384)
def smoke(model: str = "Qwen3.5-0.8B", indices: str = "1470,715", run: str = "smoke", history: str = "auto",
          feedback: bool = False):
    """Plumbing test on a small GPU with a tiny model: server, harness, code execution, scoring, result files.

    The scores mean nothing; this only shows that every piece runs before a larger GPU is paid for.
    """
    return evaluate(model, run=run, per_kind=0, indices=indices, concurrency=2, max_len=32768,
                    max_turns=4, max_tokens=700, item_timeout=600, history=history, feedback=feedback)


@app.function(image=eval_image, volumes=VOLUMES, gpu=["H100", "A100-80GB"], timeout=3 * 3600, cpu=8, memory=32768)
def loogle(model: str = "Qwen3.5-9B", run: str = "", indices: str = "", per_kind: int = 0, concurrency: int = 16,
           window: int = 262144, history: str = "auto", feedback: bool = False):
    """A model as the root (and sub-model) in the paper's harness, on held-out LooGLE-v2 items.

    indices: item numbers from train/cohort.py; per_kind: the driver's own N-per-kind sample; neither: all 206.
    window: the server's context window in tokens. The paper evaluates with 262,144; the harness's prompt
    tells the model a sub-call takes about 500K characters, which does not fit in half of that.
    history, feedback: see the top of this file.
    """
    if not run:
        raise ValueError("give the run a name with --run; results go to a folder of that name")
    return evaluate(model, run=run, per_kind=per_kind, indices=indices, concurrency=concurrency,
                    max_len=window, item_timeout=ITEM_SECONDS, history=history, feedback=feedback)


def llama_serving(gguf: str, adapter: str, slots: int, slot_tokens: int) -> Serving:
    """The Mac's 4-bit model file with llama.cpp, and an adapter file beside it if given."""
    import sftdata

    gguf_path = f"{MODELS_DIR}/gguf/{gguf}"
    adapter_path = f"{MODELS_DIR}/gguf/{adapter}" if adapter else ""
    return Serving(own_template=lambda: sftdata.gguf_chat_template(gguf_path),
                   start=lambda log, template: start_llama(gguf_path, adapter_path, log, slots, slot_tokens, template),
                   note=read_note(adapter_path.removesuffix(".gguf") + ".json") if adapter else {},
                   llama=True, facts={"server": "llama.cpp", "gguf": gguf, "adapter": adapter, "slots": slots})


def gguf_name(adapter: str) -> str:
    return "q4-" + (adapter.removesuffix(".gguf") if adapter else "base")


def run_gguf(run: str, adapter: str, gguf: str, indices: str, per_kind: int, concurrency: int, slots: int,
             slot_tokens: int, history: str = "auto", feedback: bool = False) -> dict:
    if not run:
        raise ValueError("give the run a name with --run")
    return evaluate(gguf_name(adapter), run=run, per_kind=per_kind, indices=indices, concurrency=concurrency,
                    max_len=slot_tokens, item_timeout=ITEM_SECONDS,
                    serving=llama_serving(gguf, adapter, slots, slot_tokens), history=history, feedback=feedback)


@app.function(image=llama_eval_image, volumes=VOLUMES, gpu=["L40S", "A100-80GB", "H100"], timeout=3 * 3600, cpu=8,
              memory=32768)
def loogle_gguf(run: str = "", adapter: str = "", gguf: str = "Qwen_Qwen3.5-9B-Q4_K_M.gguf", indices: str = "",
                per_kind: int = 0, concurrency: int = 8, slots: int = 16, slot_tokens: int = 24576,
                history: str = "auto", feedback: bool = False):
    """The Mac's 4-bit model file under llama.cpp, with an adapter if given, in the same evaluation.

    adapter: a file name in the volume's gguf folder (from adapter_gguf). Each of the server's `slots`
    holds one request of up to `slot_tokens` tokens, which is enough for the trained model's short
    sub-calls; an untrained model's very long sub-calls would be refused.
    history: "auto" follows the note file beside the adapter, as `bonsai ask` does on the Mac.
    """
    return run_gguf(run, adapter, gguf, indices, per_kind, concurrency, slots, slot_tokens, history, feedback)


@app.function(image=llama_eval_image, volumes=VOLUMES, gpu=["L4", "A10"], timeout=3600, cpu=4, memory=16384)
def loogle_gguf_small(run: str = "", adapter: str = "", gguf: str = "Qwen_Qwen3.5-9B-Q4_K_M.gguf",
                      indices: str = "", concurrency: int = 1, slots: int = 4, slot_tokens: int = 32768,
                      history: str = "auto", feedback: bool = False):
    """The same 4-bit evaluation on the cheapest GPU that fits it, one item at a time.

    This is what a single question would cost if the whole thing ran on Modal for one person.
    """
    return run_gguf(run, adapter, gguf, indices, 0, concurrency, slots, slot_tokens, history, feedback)


# --------------------------------------------------------------------------- chains of tasks with hand-over

GATED = f"{HARNESS}/experiments/sec4.3_recursion_composition"    # the paper's gated-chain experiment
# The paper's settings for its three ways of running a chain (its eval.sh). gflat: one run does every task
# (unlock only). ghint: unlock and handoff, with the protocol spelled out, for a model not trained on it.
# gplain: unlock and handoff with no instruction and a progress line, for a model trained on the hand-over examples.
CHAIN_SETTINGS = {"gflat": ["--max-iterations", "80"], "ghint": ["--max-iterations", "60"],
                  "gplain": ["--header", "post", "--max-iterations", "20"]}


def run_with_deadline(cmd: list[str], seconds: float, cwd: str | None = None, env: dict | None = None) -> bool:
    """Run a command to its end or to a time limit, whichever comes first. False if the limit was reached.

    The command gets a process group of its own, and at the limit the whole group is killed: the command
    and every process it started. Killing the command alone would leave its workers running.
    """
    import signal

    proc = subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True)
    try:
        proc.wait(timeout=seconds)
        return True
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        return False


def check_chain_request(indices: str, length: int, conds: str, minutes: int, function_hours: float) -> None:
    """Refuse a chain run that cannot work, before a GPU is started for it."""
    count = len([x for x in indices.split(",") if x.strip()])
    if not 1 <= length <= 8:
        raise ValueError("a chain has 1 to 8 tasks (--length)")
    if count < length:
        raise ValueError(f"{count} items do not make one chain of {length}")
    wanted = conds.split(",")
    unknown = [c for c in wanted if c not in CHAIN_SETTINGS]
    if unknown or len(set(wanted)) != len(wanted):
        raise ValueError(f"conds must be different names among {sorted(CHAIN_SETTINGS)}, comma separated, not {conds!r}")
    if minutes * len(wanted) > (function_hours - 0.5) * 60:
        raise ValueError(f"{len(wanted)} conditions of {minutes} minutes each do not fit this job's {function_hours:g} "
                         "hours with room to load the model; give fewer --minutes or fewer --conds")


def make_chains(count: int, length: int, seed: int, limit: int = 0) -> list[list[int]]:
    """Positions 0..count-1 in a shuffled order, cut into chains of `length`; a remainder too short for a chain is left out."""
    import random

    order = list(range(count))
    random.Random(seed).shuffle(order)
    chains = [order[i:i + length] for i in range(0, count - length + 1, length)]
    return chains[:limit] if limit else chains


def run_chains(served: str, out_dir: str, indices: str, length: int, conds: str, workers: int, max_tokens: int,
               seed: int, minutes: int, limit: int, sub_thinking: bool = False) -> dict:
    """Chains built from LooGLE items, run by the paper's own gated-chain runner (run_gated.py) and summed up by
    its stats.py. Each task is scored by the benchmark's scorer; a task after a failed one counts as zero.

    Where this differs from the paper's eval.sh, so the numbers are not the paper's table for another model:
    sub-calls run with thinking off unless `sub_thinking` (the paper: on, with 24,576 tokens), as in this
    project's other runs of the 9B; a reply may be `max_tokens` long (the paper: 8,192); and every run gets a
    time limit of ITEM_SECONDS (the paper: none for gplain, an hour for the other two), times the chain's
    length for gflat, where one run does all the tasks.
    """
    wanted = [int(x) for x in indices.split(",") if x.strip()]
    chains = make_chains(len(wanted), length, seed, limit)
    if not chains:
        raise ValueError(f"{len(wanted)} items do not make one chain of {length}")
    # the runner names tasks by the data set's own ids; look them up for the item numbers
    pool_path, chains_path = f"{out_dir}/pool.json", f"{out_dir}/chains.json"
    code = r"""
import json, sys
from datasets import load_dataset
import loogle_v2_real.env as E
wanted = [int(x) for x in sys.argv[1].split(",")]
ids = load_dataset(E.HF_DATASET, split="test").select(wanted)["id"]
assert len(set(ids)) == len(wanted), "two items share an id"
json.dump([{"env": "loogle", "key": k, "id": n, "orig": str(i)} for n, (i, k) in enumerate(zip(wanted, ids))],
          open(sys.argv[2], "w"), indent=0)
"""
    offline = {**os.environ, "HF_HUB_OFFLINE": "1"}
    subprocess.run([HARNESS_PY, "-c", code, ",".join(map(str, wanted)), pool_path], check=True, env=offline)
    Path(chains_path).write_text(json.dumps({"note": f"chains of {length} from {len(wanted)} LooGLE items, seed {seed}",
                                             "chains": chains, "items": [[wanted[p] for p in c] for c in chains]}))
    print(f"{len(chains)} chains of {length}:", [[wanted[p] for p in c] for c in chains])
    summary = {}
    for cond in conds.split(","):
        cond_dir = f"{out_dir}/{cond}"
        # one run does all the tasks of a chain in gflat, so its time limit is the chain's
        per_run = ITEM_SECONDS * (length if cond == "gflat" else 1)
        cmd = [HARNESS_PY, f"{GATED}/run_gated.py", "--base-url", f"http://127.0.0.1:{PORT}/v1", "--model", served,
               "--conds", cond, *CHAIN_SETTINGS[cond], "--chains-file", chains_path, "--temperature", "0",
               "--max-tokens", str(max_tokens), "--timeout", str(per_run), "--workers", str(workers),
               "--save-traj", "--resume", "--out", cond_dir] + (["--sub-thinking"] if sub_thinking else [])
        # The runner executes model-written code inside its own worker processes with no limit on one block, so
        # a block that never returns would hold the GPU; the whole condition gets a wall-clock limit instead.
        if not run_with_deadline(cmd, minutes * 60, cwd=GATED, env={**offline, "GATED_POOL": pool_path}):
            print(f"{cond}: stopped after {minutes} minutes; chains that finished are kept, and a rerun with the "
                  "same name continues")
        done = subprocess.run([HARNESS_PY, f"{GATED}/stats.py", cond_dir], capture_output=True, text=True, cwd=GATED)
        print(done.stdout.strip() or done.stderr.strip()[-2000:])
        line = done.stdout.strip().split("\n")[-1] if done.stdout.strip() else ""
        summary[cond] = json.loads(line[line.index("{"):]) if "{" in line else {"error": "no finished chains"}
    Path(out_dir, "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


CHAIN_JOB_HOURS = 4


def chain_settings(indices: str, length: int, seed: int, max_tokens: int, sub_thinking: bool) -> dict:
    """What a chain run's name stands for, besides the layout. The runner tells a finished chain from an
    unfinished one by its number alone, so a rerun under the same name must build the same chains.
    (`limit` is left out on purpose: it only decides how many of those chains are run.)"""
    return {"chain_items": indices, "chain_length": length, "chain_seed": seed, "chain_max_tokens": max_tokens,
            "chain_sub_thinking": sub_thinking}


@app.function(image=eval_image, volumes=VOLUMES, gpu=["H100", "A100-80GB"], timeout=CHAIN_JOB_HOURS * 3600, cpu=16,
              memory=65536)
def chains(model: str = "", run: str = "", indices: str = "", length: int = 3, conds: str = "gplain", workers: int = 8,
           window: int = 262144, history: str = "auto", max_tokens: int = 6000, seed: int = 0, minutes: int = 90,
           limit: int = 0, sub_thinking: bool = False):
    """The paper's gated-chain test on LooGLE items: a task must be answered correctly (2 attempts) to release
    the next one, and `handoff` gives the released task to a fresh run.

    model: a model folder on the volume (a merged copy from sft). indices: item numbers the model answers
    correctly on its own (python3 train/report.py --solved <run folders> prints them), cut into chains of
    `length` in an order fixed by `seed`. conds: gplain (trained on hand-over), ghint (told the protocol),
    gflat (one run does all tasks), comma separated. minutes: wall-clock limit for each of them.
    See run_chains for where the settings differ from the paper's.
    """
    if not run or not model or not indices:
        raise ValueError("give --model, --run and --indices")
    check_chain_request(indices, length, conds, minutes, CHAIN_JOB_HOURS)
    return evaluate(model, run=run, per_kind=0, indices=indices, concurrency=workers, max_len=window, history=history,
                    settings=chain_settings(indices, length, seed, max_tokens, sub_thinking),
                    work=lambda served, out_dir: run_chains(served, out_dir, indices, length, conds, workers,
                                                            max_tokens, seed, minutes, limit, sub_thinking))


@app.function(image=llama_eval_image, volumes=VOLUMES, gpu=["L40S", "A100-80GB", "H100"],
              timeout=CHAIN_JOB_HOURS * 3600, cpu=16, memory=65536)
def chains_gguf(run: str = "", adapter: str = "", gguf: str = "Qwen_Qwen3.5-9B-Q4_K_M.gguf", indices: str = "",
                length: int = 3, conds: str = "gplain", workers: int = 4, slots: int = 16, slot_tokens: int = 24576,
                history: str = "auto", max_tokens: int = 6000, seed: int = 0, minutes: int = 90, limit: int = 0,
                sub_thinking: bool = False):
    """The same chain test with the Mac's 4-bit file and an adapter under llama.cpp. gflat keeps every task in
    one conversation and will outgrow a slot of this size; gplain and ghint are the ones to run here."""
    if not run or not indices:
        raise ValueError("give --run and --indices")
    check_chain_request(indices, length, conds, minutes, CHAIN_JOB_HOURS)
    return evaluate(gguf_name(adapter), run=run, per_kind=0, indices=indices, concurrency=workers, max_len=slot_tokens,
                    serving=llama_serving(gguf, adapter, slots, slot_tokens), history=history,
                    settings=chain_settings(indices, length, seed, max_tokens, sub_thinking),
                    work=lambda served, out_dir: run_chains(served, out_dir, indices, length, conds, workers,
                                                            max_tokens, seed, minutes, limit, sub_thinking))


# --------------------------------------------------------------------------- this project's own loop

PROJECT = "/root/project"                 # the parts of this project the loop needs, as added to the image
WORK = "/tmp/project"                     # a copy of them, which scripts can write beside
MAC_GGUF = "Qwen_Qwen3.5-9B-Q4_K_M.gguf"
MAC_ADAPTER = "sft-loogle-a-epoch-3-lora-f16.gguf"
MAC_CONTEXT = 49152                       # what `bonsai ask` gives its model server: two slots of 24,576 tokens
LOOP_JOB_HOURS = 2


def with_project(base: modal.Image) -> modal.Image:
    """Add this project's own loop: the bonsai package (the code, and also the folder the question set is
    about), the three scripts that measure the loop, the questions and the coding tasks, the box for a
    rented container, and the earlier run that box_check.py sets its scores beside. Read from this machine
    when a run starts. This must be an image's last step."""
    if not modal.is_local():
        return base
    root = Path(__file__).resolve().parent.parent
    skip = ["**/__pycache__", "**/.DS_Store"]
    return (base.add_local_dir(str(root / "bonsai"), f"{PROJECT}/bonsai", ignore=skip)
            .add_local_dir(str(root / "measure" / "questions"), f"{PROJECT}/measure/questions", ignore=skip)
            .add_local_file(str(root / "measure" / "ask_set.py"), f"{PROJECT}/measure/ask_set.py")
            .add_local_file(str(root / "measure" / "box_check.py"), f"{PROJECT}/measure/box_check.py")
            .add_local_file(str(root / "measure" / "code_set.py"), f"{PROJECT}/measure/code_set.py")
            .add_local_dir(str(root / "measure" / "tasks"), f"{PROJECT}/measure/tasks", ignore=skip)
            .add_local_file(str(root / "train" / "report.py"), f"{PROJECT}/train/report.py")
            .add_local_file(str(root / "train" / "cloudbox.py"), f"{PROJECT}/train/cloudbox.py")
            .add_local_dir(str(root / "train" / "results" / "q4-sft-a-e3-s54"),
                           f"{PROJECT}/train/results/q4-sft-a-e3-s54", ignore=["trace_*.json", "server.log"]))


# llama.cpp's GPU server, numpy and pytest for the session as the Docker box has them, and the server under
# the name bonsai/server.py looks for
loop_image = with_project(llama_image.pip_install("numpy==2.5.5", "pytest==9.2.0")
                          .run_commands("ln -sf /app/llama-server /usr/local/bin/llama-server"))


def loop_config(gguf: str, adapter: str, ask: dict | None = None) -> str:
    """bonsai's settings file for a container: the built-in settings, with the model files where the volume
    has them and anything given for `[ask]`."""
    lines = ["[model]", f"path = {json.dumps(f'{MODELS_DIR}/gguf/{gguf}')}",
             f"adapter = {json.dumps(f'{MODELS_DIR}/gguf/{adapter}' if adapter else '')}"]
    if ask:
        lines.append("[ask]")
        lines += [f"{key} = {json.dumps(value)}" for key, value in ask.items()]
    return "\n".join(lines) + "\n"


def loop_setup(out_dir: str, gguf: str, adapter: str, ask: dict | None = None) -> str:
    """Inside the container, before bonsai is imported: a copy of the project that scripts can write beside,
    the paper's scorer where box_check.py looks for it, a home folder for bonsai on the results volume (its
    settings, and the transcripts `bonsai ask` saves), and the process box in place of Docker. Returns the
    copy's folder."""
    import shutil
    import sys

    shutil.copytree(PROJECT, WORK, dirs_exist_ok=True)
    if not os.path.lexists(f"{WORK}/harness-cg"):
        os.symlink(HARNESS, f"{WORK}/harness-cg")
    for folder in (f"{WORK}/measure", f"{WORK}/train", WORK):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    home = f"{out_dir}/home"
    os.makedirs(home, exist_ok=True)
    os.environ["BONSAI_HOME"] = home
    Path(home, "config.toml").write_text(loop_config(gguf, adapter, ask))
    import cloudbox

    cloudbox.install()
    return WORK


class saving_results:
    """While a job works, what it has finished reaches the volume every minute, so a job that is stopped
    early can be continued."""

    def __enter__(self):
        self._done = threading.Event()

        def keep_saving() -> None:
            while not self._done.wait(60):
                try:
                    results.commit()
                except Exception as e:  # noqa: BLE001 - a failed save must not end the job
                    print("could not save results yet:", e)
        threading.Thread(target=keep_saving, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        self._done.set()
        results.commit()


def record_loop_run(out_dir: str, settings: dict, began: float, **more) -> None:
    """One line per job in the run's folder: what the run name stands for, and what the job took."""
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        gpu = ""
    with open(f"{out_dir}/run_info.jsonl", "a") as f:
        f.write(json.dumps({**settings, **more, "gpu": gpu, "total_s": round(time.monotonic() - began)}) + "\n")


# What the session in the process box is asked to try. Each line prints what happened.
BOX_PROBE = '''
import os, socket
print("account", os.getuid(), os.getgid())
print("environment", sorted(os.environ))
for path in ("/results/written-by-the-session", "/models/written-by-the-session", "/tmp/project/bonsai/written-by-the-session"):
    try:
        open(path, "w").close()
        print("write", path, "WORKED")
    except OSError as e:
        print("write", path, type(e).__name__)
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3).close()
    print("network WORKED")
except OSError as e:
    print("network", type(e).__name__)
import numpy
print("numpy", numpy.__version__, int(numpy.arange(4).sum()))
print("sub-call", llm_query("ping"))
'''


@app.function(image=loop_image, volumes=VOLUMES, gpu=["T4", "L4", "A10"], timeout=1200, cpu=4, memory=16384,
              block_network=True)
def loop_check(adapter: str = MAC_ADAPTER, gguf: str = MAC_GGUF):
    """What this project's own loop needs in a container, tried in a few minutes before a longer job is paid
    for: the options bonsai gives the model server, the process box and what it is kept from, the model with
    its adapter in two slots of the Mac's size, and one short reply."""
    import socket

    out_dir = f"{RESULTS_DIR}/loop-check"
    found: dict = {}
    version = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
    found["server_version"] = (version.stdout + version.stderr).strip().splitlines()[:2]
    help_text = subprocess.run(["llama-server", "--help"], capture_output=True, text=True).stdout
    found["options_missing"] = [o for o in ("--ctx-checkpoints", "--cache-ram", "--sleep-idle-seconds", "--no-webui",
                                            "--spec-type", "draft-mtp", "--jinja", "--lora") if o not in help_text]
    found["jinja_line"] = next((line.strip() for line in help_text.splitlines() if "--jinja" in line), "")
    print("model server:", found["server_version"], "| options it lacks:", found["options_missing"] or "none")

    loop_setup(out_dir, gguf, adapter, {"context": MAC_CONTEXT})
    import cloudbox

    from bonsai import ask, config, rlm
    from bonsai.server import Server

    with cloudbox.ProcessBox(lambda prompts, batched: {"response": "pong"}) as box:
        box.load_context("doc")
        found["session"] = box.execute(BOX_PROBE).stdout.splitlines() + [f"python {box.info.get('python')}",
                                                                           f"memory cap {box.info.get('mem_cap_mb')} MB"]
    print("the session in the process box:\n  " + "\n  ".join(found["session"]))
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
        found["job_network"] = "WORKED"
    except OSError as e:
        found["job_network"] = type(e).__name__
    found["items_on_the_volume"] = len(os.listdir(f"{RESULTS_DIR}/items")) if os.path.isdir(f"{RESULTS_DIR}/items") else 0
    print("the job's own network:", found["job_network"], "| benchmark items on the volume:", found["items_on_the_volume"])

    cfg = config.load()
    server = Server(ask.server_config(cfg), name=ask.SERVER_NAME, adapter_on=bool(adapter))
    began = time.monotonic()
    try:
        server.ensure(timeout=900)
        found["server_start_s"] = round(time.monotonic() - began, 1)
        props = server.client.props()
        found["slots"] = [props.get("total_slots"), (props.get("default_generation_settings") or {}).get("n_ctx")]
        found["adapters"] = [(os.path.basename(str(a.get("path", ""))), a.get("scale")) for a in server.client.adapters()]
        model = rlm.LlamaModel(server.client)
        found["sub_call_room"] = model.sub_call_room()
        question = "What is 17 plus 26? Answer with the number only."
        found["prompt_tail"] = model.render([{"role": "user", "content": question}])[-60:]
        reply = model.sub(question)
        found["reply"] = {k: reply.get(k) for k in ("text", "prompt_tokens", "reply_tokens", "reply_ms", "stop")}
    finally:
        server.stop()
    print("the model as `bonsai ask` starts it:", json.dumps({k: found.get(k) for k in (
        "server_start_s", "slots", "adapters", "sub_call_room", "prompt_tail", "reply")}))
    Path(out_dir, "check.json").write_text(json.dumps(found, indent=1))
    results.commit()
    return found


@app.function(image=loop_image, volumes=VOLUMES, gpu=["L4", "A10"], timeout=LOOP_JOB_HOURS * 3600, cpu=4,
              memory=16384, block_network=True)
def folder_questions(run: str = "", cases: str = "adapter,plain", answer_at_limit: bool = True,
                     sub_call_size: str = "auto", turns: int = 0, minutes: float = 0, only: str = "", show: bool = False,
                     adapter: str = MAC_ADAPTER, gguf: str = MAC_GGUF):
    """The questions about this project's own folder (measure/ask_set.py), asked through `bonsai ask` as on the
    Mac: the 4-bit file, with the adapter or without, two server slots of 24,576 tokens, the same prompts.
    What differs: the box is a process of this container, and nothing is paced.

    cases: adapter, plain, adapter+text, plain+text, comma separated. answer_at_limit, sub_call_size: the two
    settings of 2026-11-26 as `[ask]` has them (auto, real or paper); --no-answer-at-limit --sub-call-size paper
    is the loop as it was before. turns, minutes: the limits of one question (0: bonsai's own, 12 turns and 20 minutes).
    only: question ids, comma separated. show: print every run in full.
    """
    if not run:
        raise ValueError("give the run a name with --run; results go to a folder of that name")
    out_dir = f"{RESULTS_DIR}/{run}"
    os.makedirs(out_dir, exist_ok=True)
    settings = {"job": "folder_questions", "gguf": gguf, "adapter": adapter, "answer_at_limit": answer_at_limit,
                "sub_call_size": sub_call_size, "turns": turns, "minutes": minutes}
    same_settings_as_before(out_dir, settings)
    began = time.monotonic()
    work = loop_setup(out_dir, gguf, adapter, {"context": MAC_CONTEXT, "answer_at_limit": answer_at_limit,
                                               "sub_call_size": sub_call_size})
    import ask_set

    argv = ["--cases", *[c.strip() for c in cases.split(",") if c.strip()], "--folder", f"{work}/bonsai",
            "--questions", f"{work}/measure/questions/bonsai.json", "--out", f"{out_dir}/ask_set.json", "--fast"]
    argv += (["--turns", str(turns)] if turns else []) + (["--minutes", str(minutes)] if minutes else [])
    argv += (["--only", *[q.strip() for q in only.split(",") if q.strip()]] if only else []) + (["--show"] if show else [])
    code = None
    try:
        with saving_results():
            code = ask_set.main(argv)
    finally:
        record_loop_run(out_dir, settings, began, cases=cases, exit_code=code)
        results.commit()
    return code


@app.function(image=loop_image, volumes=VOLUMES, gpu=["L4", "A10"], timeout=LOOP_JOB_HOURS * 3600, cpu=4,
              memory=16384, block_network=True)
def benchmark_items(run: str = "", indices: str = "", part: str = "all", answer_at_limit: bool = False,
                    sub_call_size: str = "paper", max_turns: int = 12, minutes: float = 20, context: int = MAC_CONTEXT,
                    adapter: str = MAC_ADAPTER, gguf: str = MAC_GGUF):
    """Benchmark questions through the loop of bonsai/rlm.py (measure/box_check.py), with the Mac's model file,
    adapter and slot size, scored by the paper's scorer. What differs from the Mac: the box is a process of
    this container, and nothing is paced.

    indices: item numbers that export_items has put on the volume, comma separated. part: names this job's
    result file, so that several jobs can share the items of one run between them. answer_at_limit,
    sub_call_size: off and "paper" give the loop the settings of the paper's harness; on and "real" give it
    what `bonsai ask` has. minutes: the time limit of one question (0: none).
    """
    if not run or not indices:
        raise ValueError("give --run and --indices")
    out_dir = f"{RESULTS_DIR}/{run}"
    os.makedirs(f"{out_dir}/data", exist_ok=True)
    settings = {"job": "benchmark_items", "gguf": gguf, "adapter": adapter, "answer_at_limit": answer_at_limit,
                "sub_call_size": sub_call_size, "max_turns": max_turns, "minutes": minutes, "context": context}
    same_settings_as_before(out_dir, settings)
    began = time.monotonic()
    loop_setup(out_dir, gguf, adapter)
    import box_check

    if not os.path.lexists(f"{out_dir}/data/items"):
        os.symlink(f"{RESULTS_DIR}/items", f"{out_dir}/data/items")
    box_check.DATA = f"{out_dir}/data"           # the items, and the transcripts it saves beside them
    argv = [*[x.strip() for x in indices.split(",") if x.strip()],
            "--adapter", f"{MODELS_DIR}/gguf/{adapter}" if adapter else "none", "--model", f"{MODELS_DIR}/gguf/{gguf}",
            "--context", str(context), "--max-turns", str(max_turns), "--minutes", str(minutes), "--fast",
            "--sub-call-size", sub_call_size, "--out", f"{out_dir}/box_check-{part}.json"]
    argv += ["--answer-at-limit"] if answer_at_limit else []
    code = None
    try:
        with saving_results():
            code = box_check.main(argv)
    finally:
        record_loop_run(out_dir, settings, began, part=part, indices=indices, exit_code=code)
        results.commit()
    return code


@app.function(image=loop_image, volumes=VOLUMES, gpu=["L4", "A10"], timeout=LOOP_JOB_HOURS * 3600, cpu=4,
              memory=16384, block_network=True)
def code_tasks(run: str = "", cases: str = "plain", turns: int = 0, minutes: float = 0, only: str = "",
               show: bool = False, adapter: str = MAC_ADAPTER, gguf: str = MAC_GGUF):
    """The small coding tasks (measure/code_set.py), given to `bonsai code` as on the Mac: the 4-bit file, two
    server slots of 24,576 tokens, the same prompt and the same five functions for the project's files. What
    differs: the box is a process of this container, and nothing is paced. The tasks themselves are checked
    first (each fails as given and passes with its solution), so a broken set costs no model time.

    cases: plain (what `bonsai code` uses), adapter, comma separated. turns, minutes: the limits of one task
    (0: bonsai's own, 20 turns and 30 minutes). only: task ids, comma separated. show: print every run in full.
    """
    if not run:
        raise ValueError("give the run a name with --run; results go to a folder of that name")
    out_dir = f"{RESULTS_DIR}/{run}"
    os.makedirs(out_dir, exist_ok=True)
    settings = {"job": "code_tasks", "gguf": gguf, "adapter": adapter, "turns": turns, "minutes": minutes}
    same_settings_as_before(out_dir, settings)
    began = time.monotonic()
    work = loop_setup(out_dir, gguf, adapter, {"context": MAC_CONTEXT})
    import code_set

    argv = ["--cases", *[c.strip() for c in cases.split(",") if c.strip()], "--tasks", f"{work}/measure/tasks/code",
            "--out", f"{out_dir}/code_set.json", "--fast"]
    argv += (["--turns", str(turns)] if turns else []) + (["--minutes", str(minutes)] if minutes else [])
    argv += (["--only", *[t.strip() for t in only.split(",") if t.strip()]] if only else []) + (["--show"] if show else [])
    code = None
    try:
        with saving_results():
            code = code_set.main(argv)
    finally:
        record_loop_run(out_dir, settings, began, cases=cases, exit_code=code)
        results.commit()
    return code


# --------------------------------------------------------------------------- training

TRACES_REPO = "a1zhang/synthetic-rlm-sft-data"   # the paper's released traces, one file per benchmark family
ADAPTERS_DIR = f"{MODELS_DIR}/adapters"
# The matrices an adapter attaches to: attention and feed-forward projections of all 32 text layers.
# 8 layers use ordinary attention (self_attn), 24 the recurrent kind (linear_attn). The vision tower
# and the draft head (mtp) are left alone.
LORA_TARGETS = (r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                r"|mlp\.(gate|up|down)_proj)")
THINKING_OFF_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# flash-linear-attention supplies the fast kernel for the recurrent layers; without it
# transformers falls back to a slow reference implementation.
train_image = with_own_code(image.uv_pip_install("peft==0.21.3", "flash-linear-attention==0.6.0"))


def load_samples(tok, model_dir: str, family: str, holdout_per_kind: int, seed: int, max_tokens: int,
                 history: str = "template", handover: int = 0, handover_holdout: int = 12):
    """Traces -> tokenized samples: (LooGLE training samples, hand-over training samples, held-out samples, numbers).

    history: how past replies are written in the prompts ("template": the model's own chat template;
    "keep-think": every past reply keeps its empty think block, see sftdata.py). handover: how many of the
    paper's hand-over examples to add (0 = none, negative = all); `handover_holdout` of their chains are held out.
    """
    from huggingface_hub import hf_hub_download

    import sftdata

    path = hf_hub_download(TRACES_REPO, f"data/{family}.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(path)]
    kept = [r for r in rows if sftdata.keep_row(r)]
    train_rows, held_rows = sftdata.split_rows(kept, holdout_per_kind, seed)
    encode = sample_encoder(tok, model_dir, history)

    train = [encode(s) for r in train_rows for s in sftdata.turn_samples(r)]
    held = [encode(s) for r in held_rows for s in sftdata.turn_samples(r)]
    size = lambda x: len(x["prompt"]) + len(x["target"])  # noqa: E731
    stats = {"history": history, "trace_rows": len(rows), "kept_rows": len(kept), "train_rows": len(train_rows),
             "held_rows": len(held_rows), "train_samples": len(train), "held_samples": len(held),
             "dropped_too_long": sum(size(x) > max_tokens for x in train),
             "train_tokens": sum(map(size, train)), "train_target_tokens": sum(len(x["target"]) for x in train),
             "longest_sample": max(map(size, train)), "longest_target": max(len(x["target"]) for x in train)}
    train = [x for x in train if size(x) <= max_tokens]

    extra: list[dict] = []
    if handover:
        path = hf_hub_download(sftdata.HANDOVER_REPO, sftdata.HANDOVER_FILE, repo_type="dataset")
        chain_rows = [json.loads(line) for line in open(path)]
        extra_rows, extra_held_rows = sftdata.split_handover(chain_rows, handover, handover_holdout, seed)
        extra = [encode(s) for s in map(sftdata.handover_sample, extra_rows) if s]
        extra_held = [encode(s) for s in map(sftdata.handover_sample, extra_held_rows) if s]
        stats["handover"] = {"rows": len(chain_rows), "train_samples": len(extra), "held_samples": len(extra_held),
                             "dropped_too_long": sum(size(x) > max_tokens for x in extra),
                             "train_tokens": sum(map(size, extra)),
                             "train_target_tokens": sum(len(x["target"]) for x in extra),
                             "longest_sample": max(map(size, extra), default=0)}
        extra = [x for x in extra if size(x) <= max_tokens]
        held += [x for x in extra_held if size(x) <= max_tokens]
    return train, extra, held, stats


def sample_encoder(tok, model_dir: str, history: str):
    """A function that turns one sample (the messages before a turn, and the turn) into token ids, with the
    messages written exactly as the model server writes them in the given layout."""
    import bonsai_prompt
    import sftdata

    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    own = tok.chat_template if isinstance(tok.chat_template, str) else sftdata.read_chat_template(model_dir)
    template = sftdata.chat_template_for(history, own)

    def encode(sample: dict) -> dict:
        # exactly what the model server builds at evaluation time: the chat template of this layout, thinking off
        prompt = tok.apply_chat_template(sample["history"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False, chat_template=template)
        if not prompt.endswith(THINKING_OFF_TAIL):
            raise ValueError("unexpected end of the rendered prompt: " + repr(prompt[-80:]))
        if history == "keep-think":
            # ...and exactly what bonsai writes on the Mac for the same messages (bonsai/prompt.py)
            mac = bonsai_prompt.conversation(sample["history"])
            if mac != prompt:
                at = next((i for i, (a, b) in enumerate(zip(mac, prompt)) if a != b), min(len(mac), len(prompt)))
                raise ValueError(f"the template and bonsai/prompt.py write this conversation differently at character "
                                 f"{at}: template {prompt[max(0, at - 60):at + 60]!r}, bonsai {mac[max(0, at - 60):at + 60]!r}")
        return {"prompt": tok(prompt, add_special_tokens=False)["input_ids"],
                "target": tok(sample["target"], add_special_tokens=False)["input_ids"] + [end_id],
                "kind": sample["kind"], "uid": sample["uid"], "turn": sample["turn"]}

    return encode


def read_family(family: str) -> list[dict]:
    """Every row of one family of the paper's traces (downloaded once; the volume keeps it)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(TRACES_REPO, f"data/{family}.jsonl", repo_type="dataset")
    return [json.loads(line) for line in open(path)]


def load_mix(tok, model_dir: str, families: list[str], family_tokens: int, holdout: int, seed: int, max_tokens: int,
             history: str = "template", rows_of: Callable[[str], list[dict]] = read_family):
    """Samples from several families of the paper's traces: (training samples, held-out samples, numbers).

    The rows are the ones the paper's recipe keeps for all its families (sftdata.EXCLUDED_ALL, FASTEST_ONLY).
    Each family gives whole trajectories until their samples hold `family_tokens` tokens (0 = all of them),
    after `holdout` trajectories have been held out. A sample's kind is its family's name. Model turns are
    trimmed of white space at their edges (see sftdata.turn_samples). A sample that the keep-think layout
    still cannot write the way the Mac does (see sample_encoder) is left out and counted; more than one in
    a hundred of them stops the job."""
    import sftdata

    encode = sample_encoder(tok, model_dir, history)
    train, held, stats = [], [], {"history": history, "family_tokens": family_tokens, "families": {}}
    for family in families:
        kept = [r for r in rows_of(family) if sftdata.keep_row(r, sftdata.EXCLUDED_ALL, sftdata.FASTEST_ONLY)]
        differ = [0, 0]                            # samples the two writers disagree on, and samples seen

        def encode_row(row: dict, family: str = family, differ: list = differ) -> list[dict]:
            out = []
            for sample in sftdata.turn_samples(row, trim_replies=True):
                differ[1] += 1
                try:
                    out.append(encode({**sample, "kind": family}))
                except ValueError as e:
                    if "write this conversation differently" not in str(e):
                        raise
                    differ[0] += 1
            return out

        part, part_held, numbers = sftdata.family_share(kept, encode_row, family_tokens, holdout, seed, max_tokens)
        if differ[0] * 100 > differ[1]:
            raise ValueError(f"{family}: {differ[0]} of {differ[1]} samples cannot be written in the {history!r} layout "
                             "the way the Mac writes them")
        numbers["left_out_for_layout"] = differ[0]
        train += part
        held += part_held
        stats["families"][family] = numbers
        print(family, json.dumps(numbers))
    for key in ("train_rows", "train_samples", "held_samples", "train_tokens", "train_target_tokens", "dropped_too_long"):
        stats[key] = sum(f[key] for f in stats["families"].values())
    stats["longest_sample"] = max((sftdata.size(x) for x in train), default=0)
    stats["longest_target"] = max((len(x["target"]) for x in train), default=0)
    return train, held, stats


@app.function(image=train_image, volumes=VOLUMES, timeout=3600, cpu=8, memory=32768)
def trace_stats(model: str = "Qwen3.5-9B", families: str = "", max_tokens: int = 12000):
    """How much there is to train on in each family of the paper's released traces, counted with the model's
    tokenizer. No GPU. A sample is one model turn with everything before it; its size here is the tokens of
    its messages plus a few for each message's frame, which is within a per cent of the real prompt.

    The rows counted are the ones the paper's recipe keeps (training/sft/build_source_rows.py with the
    options of its README): clean rows, without five named groups, and only the fastest of each "best-of-3".
    Sub-call rows, which the paper trains with thinking on, are counted apart and not sized.
    """
    from huggingface_hub import hf_hub_download, list_repo_files
    from transformers import AutoTokenizer

    left_out = ("corpusqa-synth-survey-v2", "longreason-expanded-star-v3", "trick_synth-v6",
                "loogle-synth-targeted-backtrack", "loogle-synth-targeted-deadline")
    fastest_only = ("best-of-3",)
    tok = AutoTokenizer.from_pretrained(f"{MODELS_DIR}/{model}")
    names = ([f.strip() for f in families.split(",") if f.strip()] or
             sorted(f[len("data/"):-len(".jsonl")] for f in list_repo_files(TRACES_REPO, repo_type="dataset")
                    if f.startswith("data/") and f.endswith(".jsonl")))
    frame = 5                                    # tokens around one message: its role line and its end mark
    table = {}
    for family in names:
        path = hf_hub_download(TRACES_REPO, f"data/{family}.jsonl", repo_type="dataset")
        n = {"rows": 0, "not_clean": 0, "left_out": 0, "not_fastest": 0, "sub_call_rows": 0, "kept": 0, "samples": 0,
             "fit": 0, "tokens_fit": 0, "target_tokens_fit": 0, "tokens_all": 0}
        sizes, groups, kinds = [], {}, {}
        for line in open(path):
            row = json.loads(line)
            n["rows"] += 1
            group = row.get("descriptor") or ""
            if str(row.get("clean")) != "True":
                n["not_clean"] += 1
                continue
            if group in left_out:
                n["left_out"] += 1
                continue
            if group in fastest_only and str(row.get("selected_fastest")) != "True":
                n["not_fastest"] += 1
                continue
            if row.get("row_kind") == "subcall":
                n["sub_call_rows"] += 1
                continue
            messages = row["messages"]
            if not any(m["role"] == "assistant" for m in messages):
                continue
            n["kept"] += 1
            groups[group] = groups.get(group, 0) + 1
            kind = str(row.get("task_id") or "").split(":")
            kind = kind[2] if len(kind) > 2 else (row.get("procedure") or "unknown")
            kinds[kind] = kinds.get(kind, 0) + 1
            lengths = [len(ids) + frame for ids in tok([m["content"] or "" for m in messages],
                                                       add_special_tokens=False)["input_ids"]]
            live_from = int(row.get("train_from_turn") or -1)
            before, turn = 0, 0
            for m, size in zip(messages, lengths):
                if m["role"] == "assistant":
                    turn += 1
                    if not (live_from > 1 and turn < live_from):
                        total = before + size + frame
                        n["samples"] += 1
                        n["tokens_all"] += total
                        sizes.append(total)
                        if total <= max_tokens:
                            n["fit"] += 1
                            n["tokens_fit"] += total
                            n["target_tokens_fit"] += size
                before += size
        sizes.sort()
        n["median_sample"] = sizes[len(sizes) // 2] if sizes else 0
        n["largest_sample"] = sizes[-1] if sizes else 0
        n["fit_16k"] = sum(1 for x in sizes if x <= 16000)
        n["fit_32k"] = sum(1 for x in sizes if x <= 32768)
        n["groups"] = dict(sorted(groups.items(), key=lambda kv: -kv[1])[:12])
        n["kinds"] = len(kinds)
        table[family] = n
        print(family, json.dumps(n))
    models.commit()                              # the downloaded traces stay on the volume for a training run
    total = sum(v["tokens_fit"] for v in table.values())
    print(f"all families: {sum(v['kept'] for v in table.values())} trajectories, "
          f"{sum(v['samples'] for v in table.values())} samples, {sum(v['fit'] for v in table.values())} of them within "
          f"{max_tokens} tokens, holding {total / 1e6:.1f} million tokens")
    os.makedirs(f"{RESULTS_DIR}/trace-stats", exist_ok=True)
    Path(f"{RESULTS_DIR}/trace-stats/stats-{max_tokens}.json").write_text(json.dumps(table, indent=1))
    results.commit()
    return table


def sample_loss(net, sample: dict):
    """Summed loss over one sample's target tokens, the token count, and how many were the top guess."""
    import torch

    n = len(sample["target"])
    ids = torch.tensor([sample["prompt"] + sample["target"]], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # only the last n+1 positions go through the output layer: the vocabulary is large
        logits = net(input_ids=ids, logits_to_keep=n + 1).logits
    logits = logits[0, :-1].float()          # position i predicts target token i
    target = ids[0, -n:]
    loss = torch.nn.functional.cross_entropy(logits, target, reduction="sum")
    return loss, n, int((logits.argmax(-1) == target).sum())


def held_out_loss(net, samples: list[dict]) -> dict:
    import torch

    net.eval()
    total = {"loss": 0.0, "tokens": 0, "correct": 0, "exact": 0}
    by_kind: dict[str, list[float]] = {}
    with torch.no_grad():
        for s in samples:
            loss, n, correct = sample_loss(net, s)
            loss = loss.item()
            total["loss"] += loss
            total["tokens"] += n
            total["correct"] += correct
            total["exact"] += int(correct == n)
            k = by_kind.setdefault(s["kind"], [0.0, 0])
            k[0] += loss
            k[1] += n
    net.train()
    return {"loss_per_token": round(total["loss"] / total["tokens"], 4),
            "token_accuracy": round(total["correct"] / total["tokens"], 4),
            "turns_reproduced_exactly": total["exact"], "turns": len(samples),
            "by_kind": {k: round(v[0] / v[1], 4) for k, v in sorted(by_kind.items())}}


def set_template_layout(model_dir: str, history: str, note: dict) -> None:
    """Make a model folder's chat template write past replies the given way, and leave the training note in it.

    A server started on the folder then uses the layout the weights were trained with, with no option to forget.
    """
    import sftdata

    own = Path(model_dir, "chat_template.jinja")
    if own.exists():
        own.write_text(sftdata.chat_template_for(history, own.read_text()))
    settings_path = Path(model_dir, "tokenizer_config.json")
    settings = json.loads(settings_path.read_text())
    if isinstance(settings.get("chat_template"), str):
        settings["chat_template"] = sftdata.chat_template_for(history, settings["chat_template"])
        settings_path.write_text(json.dumps(settings, indent=2, ensure_ascii=False))
    if sftdata.layout_of(sftdata.read_chat_template(model_dir)) != history:
        raise ValueError(f"could not set the chat template of {model_dir} to the {history!r} layout")
    Path(model_dir, "bonsai_note.json").write_text(json.dumps(note, indent=1))


def merge_adapter(model_dir: str, adapter_dir: str, out_dir: str) -> int:
    """Write a full copy of the model with the adapter folded into its weights. Returns matrices changed.

    The copy keeps every other tensor byte for byte (vision tower, draft head), so any server or
    converter that reads the original also reads this. Its chat template is the original's too; the
    caller changes it with set_template_layout if the adapter was trained with another layout.
    """
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    cfg = json.loads(Path(adapter_dir, "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("only plain LoRA adapters are handled here")
    scale = cfg["lora_alpha"] / cfg["r"]
    adapter = load_file(f"{adapter_dir}/adapter_model.safetensors")
    deltas = {}
    for key, a in adapter.items():
        if ".lora_A." not in key:
            continue
        b = adapter[key.replace(".lora_A.", ".lora_B.")]
        # adapter: base_model.model.model.layers.N.x.lora_A.weight -> checkpoint: model.language_model.layers.N.x.weight
        module = key.split(".lora_A.")[0].removeprefix("base_model.model.")
        if not module.startswith("model.layers."):
            raise ValueError(f"unexpected adapter key {key}")
        target = "model.language_model." + module.removeprefix("model.") + ".weight"
        deltas[target] = (b.float().cuda() @ a.float().cuda()) * scale
    os.makedirs(out_dir, exist_ok=True)
    applied = 0
    for src in sorted(Path(model_dir).iterdir()):
        if src.is_dir():
            continue
        dst = Path(out_dir, src.name)
        if src.suffix != ".safetensors":
            shutil.copyfile(src, dst)
            continue
        with safe_open(str(src), framework="pt") as f:
            metadata = f.metadata()
        tensors = load_file(str(src))
        for name in list(tensors):
            if name in deltas:
                w = tensors[name]
                if w.shape != deltas[name].shape:
                    raise ValueError(f"shape mismatch for {name}: {tuple(w.shape)} vs {tuple(deltas[name].shape)}")
                tensors[name] = (w.float().cuda() + deltas[name]).to(w.dtype).cpu()
                applied += 1
        save_file(tensors, str(dst), metadata=metadata)
        del tensors
    if applied != len(deltas):
        raise ValueError(f"only {applied} of {len(deltas)} adapter matrices found a home in the checkpoint")
    del deltas
    torch.cuda.empty_cache()
    return applied


def run_sft(run: str, model: str, family: str, epochs: int, lr: float, rank: int, alpha: int, group: int,
            max_tokens: int, holdout_per_kind: int, limit: int, seed: int, warmup: int, merge_last: bool,
            history: str = "template", handover: int = 0, families: str = "", family_tokens: int = 0,
            family_holdout: int = 6, save_every: int = 0, stop_after: int = 0) -> dict:
    """families: several families at once (comma separated, or "all"), each giving `family_tokens` tokens of
    samples at most; `family` is then not used. save_every: every so many steps the adapter is saved, and a
    job that is started again under the same run name and settings goes on from the last save (a rented
    GPU can be taken away). stop_after: end the job after that step, to test exactly that."""
    import math
    import random

    import fla  # noqa: F401 - imported to fail early if the fast kernel is missing
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import sftdata

    if not run:
        raise ValueError("give the run a name with --run")
    if history not in sftdata.HISTORY_LAYOUTS:
        raise ValueError(f"history must be one of {sftdata.HISTORY_LAYOUTS}, not {history!r}")
    began = time.monotonic()
    model_dir, out_dir, adapter_root = f"{MODELS_DIR}/{model}", f"{RESULTS_DIR}/{run}", f"{ADAPTERS_DIR}/{run}"
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    gpu = torch.cuda.get_device_name(0)
    print("GPU:", gpu)

    tok = AutoTokenizer.from_pretrained(model_dir)
    if families:
        names = list(sftdata.ALL_FAMILIES) if families == "all" else [f.strip() for f in families.split(",") if f.strip()]
        unknown = [f for f in names if f not in sftdata.ALL_FAMILIES]
        if unknown or handover:
            raise ValueError(f"unknown families {unknown}" if unknown else "a mix of families does not take --handover yet")
        train, held, stats = load_mix(tok, model_dir, names, family_tokens, family_holdout, seed, max_tokens, history)
        extra, family = [], ",".join(names)
        if limit:                                  # a few samples of every family, not the first family's first ones
            random.Random(seed).shuffle(train)
    else:
        train, extra, held, stats = load_samples(tok, model_dir, family, holdout_per_kind, seed, max_tokens, history,
                                                 handover)
    if limit:
        train = train[:limit]
    # every pass sees all the LooGLE samples and its own share of the hand-over ones (each of those is used once)
    passes = [train + part for part in sftdata.spread(extra, epochs)]
    note = {"history": history, "run": run, "base_model": model, "family": family,
            "handover_samples": len(extra), "written_by": "train/modal_app.py::sft"}
    print("data:", json.dumps(stats))
    print("samples per pass:", [len(p) for p in passes])
    first = train[0]
    print("---- one sample: end of the context, then the part the loss is on ----")
    print(tok.decode(first["prompt"])[-300:] + "\n=====LOSS STARTS=====\n" + tok.decode(first["target"])[:400])

    net, loading = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, output_loading_info=True)
    if loading["missing_keys"]:
        raise RuntimeError(f"weights missing from the checkpoint: {loading['missing_keys'][:5]}")
    print("model class:", type(net).__name__, "| ignored checkpoint entries:", len(loading["unexpected_keys"]))
    net.to("cuda")
    net.config.use_cache = False
    net.gradient_checkpointing_enable()
    peft_model = get_peft_model(net, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                                                target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    params = [p for p in peft_model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()      # adapter weights in full precision; the frozen model stays 16-bit
    adapted = sum(1 for name, _ in peft_model.named_modules() if name.endswith(".lora_A"))
    print(f"adapter: rank {rank}, {adapted} matrices, {sum(p.numel() for p in params) / 1e6:.1f}M trainable weights")
    kinds = list(net.config.layer_types)
    expected = 4 * kinds.count("full_attention") + 3 * kinds.count("linear_attention") + 3 * len(kinds)
    if adapted != expected:
        raise RuntimeError(f"expected {expected} adapted matrices, found {adapted}")
    net = peft_model.get_base_model()
    net.train()

    log = {"run": run, "model": model, "gpu": gpu, "family": family, "data": stats,
           "settings": {"epochs": epochs, "lr": lr, "rank": rank, "alpha": alpha, "group": group,
                        "max_tokens": max_tokens, "seed": seed, "warmup": warmup, "limit": limit,
                        "history": history, "handover": handover, "families": families,
                        "family_tokens": family_tokens},
           "held_out": {}, "steps": []}

    def save_log() -> None:
        log["seconds"] = round(time.monotonic() - began)
        Path(out_dir, "train_log.json").write_text(json.dumps(log, indent=1))
        results.commit()

    # A job that was stopped part of the way (a rented GPU can be taken away) goes on from its last save.
    done_steps, marker = 0, Path(f"{adapter_root}/latest.json")
    if save_every and marker.exists():
        saved = json.loads(marker.read_text())
        if saved.get("settings") != log["settings"]:
            raise ValueError(f"the run name {run!r} holds a half-finished adapter trained with other settings; give this "
                             "run another name")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(peft_model, load_file(f"{adapter_root}/latest/adapter_model.safetensors"))
        done_steps = int(saved["step"])
        log["held_out"], log["steps"], log["restarts"] = saved["held_out"], saved["steps"], saved.get("restarts", 0) + 1
        print(f"going on from step {done_steps} of an earlier job under this name")

    if "0" not in log["held_out"]:
        log["held_out"]["0"] = held_out_loss(net, held)
    print("held-out before training:", json.dumps(log["held_out"]["0"]))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_steps = sum(math.ceil(len(p) / group) for p in passes)

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))   # cosine, down to a tenth

    step, seen_tokens, train_started = 0, 0, time.monotonic()
    mark = (train_started, 0)
    all_tokens = sum(len(x["prompt"]) + len(x["target"]) for p in passes for x in p)
    print(f"{all_tokens / 1e6:.1f} million tokens to train on in {total_steps} steps")
    recent: list[float] = []
    for epoch in range(1, epochs + 1):
        data = passes[epoch - 1]
        order = list(range(len(data)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        for start in range(0, len(order), group):
            batch = [data[i] for i in order[start:start + group]]
            if step < done_steps:                  # done by the job before this one
                step += 1
                all_tokens -= sum(len(x["prompt"]) + len(x["target"]) for x in batch)
                continue
            target_tokens = sum(len(x["target"]) for x in batch)
            batch_loss = 0.0
            for x in batch:
                loss, _, _ = sample_loss(net, x)
                (loss / target_tokens).backward()      # every target token in the step weighs the same
                batch_loss += loss.item()
                seen_tokens += len(x["prompt"]) + len(x["target"])
            if step == 0 and not any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in params):
                raise RuntimeError("no gradient reached the adapter")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            recent.append(batch_loss / target_tokens)
            if step % 10 == 0 or step == total_steps or step == 3:
                now = time.monotonic()
                # speed since the last report, so one-off kernel compilation at the start does not hide it
                rate = (seen_tokens - mark[1]) / (now - mark[0])
                left = (all_tokens - seen_tokens) / rate
                mark = (now, seen_tokens)
                entry = {"step": step, "epoch": epoch, "loss": round(sum(recent) / len(recent), 4),
                         "tokens_per_s": round(rate), "minutes_left": round(left / 60, 1)}
                log["steps"].append(entry)
                print(json.dumps(entry), f"| GPU memory peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
                recent = []
            if save_every and step % save_every == 0 and step < total_steps:
                peft_model.save_pretrained(f"{adapter_root}/latest")
                marker.write_text(json.dumps({"step": step, "epoch": epoch, "settings": log["settings"],
                                              "held_out": log["held_out"], "steps": log["steps"],
                                              "restarts": log.get("restarts", 0)}))
                models.commit()
                save_log()
            if stop_after and step >= stop_after:
                raise RuntimeError(f"stopped after step {step}, as asked with --stop-after")
        if str(epoch) in log["held_out"]:          # this pass was finished by the job before this one
            continue
        log["held_out"][str(epoch)] = held_out_loss(net, held)
        print(f"held-out after epoch {epoch}:", json.dumps(log["held_out"][str(epoch)]))
        peft_model.save_pretrained(f"{adapter_root}/epoch-{epoch}")
        # the note travels with the adapter: it names the prompt layout the adapter needs (see adapter_gguf)
        Path(f"{adapter_root}/epoch-{epoch}.json").write_text(json.dumps({**note, "epoch": epoch}, indent=1))
        models.commit()
        save_log()

    log["train_minutes"] = round((time.monotonic() - train_started) / 60, 1)
    if marker.exists():                            # finished: nothing is left to go on from
        marker.unlink()
        models.commit()
    if merge_last:
        merged_name = f"{run}-e{epochs}"
        del opt
        peft_model = net = None
        torch.cuda.empty_cache()
        n = merge_adapter(model_dir, f"{adapter_root}/epoch-{epochs}", f"{MODELS_DIR}/{merged_name}")
        set_template_layout(f"{MODELS_DIR}/{merged_name}", history, {**note, "epoch": epochs})
        models.commit()
        # the merged copy must behave like model + adapter: same held-out loss, within rounding
        merged = AutoModelForCausalLM.from_pretrained(f"{MODELS_DIR}/{merged_name}", dtype=torch.bfloat16).to("cuda")
        merged.config.use_cache = False
        check = held_out_loss(merged, held)
        log["merged"] = {"name": merged_name, "matrices": n, "held_out": check}
        print(f"merged {n} matrices into {merged_name}; held-out for the merged copy:", json.dumps(check))
    save_log()
    return log


@app.function(image=train_image, volumes=VOLUMES, gpu=["H100", "A100-80GB"], timeout=4 * 3600, cpu=8, memory=65536)
def sft(run: str = "", model: str = "Qwen3.5-9B", family: str = "loogle", epochs: int = 3, lr: float = 1e-4,
        rank: int = 32, alpha: int = 64, group: int = 4, max_tokens: int = 12000, holdout_per_kind: int = 1,
        limit: int = 0, seed: int = 0, warmup: int = 10, merge_last: bool = True, history: str = "template",
        handover: int = 0, save_every: int = 0):
    """Fit a LoRA adapter to the paper's released traces for one benchmark family, then fold it into a model copy.

    group: samples per optimizer step. limit: use only the first N samples. history: "keep-think" trains
    with past replies written exactly as generated (see sftdata.py); the adapter's note and the merged
    copy's chat template then say so. handover: add this many of the paper's hand-over examples, spread
    over the passes (negative = all of them). save_every: save the adapter every so many steps, so that a
    job started again under the same name goes on from the last save and not from the beginning (the run
    with --handover 3000 takes 1.7 hours, and on 2026-11-26 it was interrupted after 40 minutes).
    """
    return run_sft(run, model, family, epochs, lr, rank, alpha, group, max_tokens, holdout_per_kind, limit, seed,
                   warmup, merge_last, history, handover, save_every=save_every)


@app.function(image=train_image, volumes=VOLUMES, gpu=["H100", "A100-80GB"], timeout=8 * 3600, cpu=8, memory=65536)
def sft_wide(run: str = "", model: str = "Qwen3.5-9B", families: str = "all", family_tokens: int = 8_000_000,
             lr: float = 1e-4, rank: int = 32, alpha: int = 64, group: int = 4, max_tokens: int = 12000,
             family_holdout: int = 6, seed: int = 0, warmup: int = 10, merge_last: bool = False,
             history: str = "keep-think", save_every: int = 400):
    """One adapter over several families of the paper's traces at once, one pass: the wider training.

    families: "all" (the eight the paper released) or names, comma separated. family_tokens: how many tokens of
    samples each family gives at most, so that the two largest families do not outweigh the other six;
    trace_stats shows what each holds (195 million tokens in all within 12,000 a sample, about 13 hours of
    an H100; the default takes about 50 million). The adapter is saved every `save_every` steps, and a job
    started again under the same name goes on from there. No merged full-precision copy is made unless
    asked for (--merge-last): the 4-bit evaluations take the adapter as a file (adapter_gguf).
    """
    return run_sft(run, model, "", 1, lr, rank, alpha, group, max_tokens, 1, 0, seed, warmup, merge_last, history, 0,
                   families, family_tokens, family_holdout, save_every)


@app.function(image=train_image, volumes=VOLUMES, gpu=["L4", "A10", "L40S"], timeout=1800, cpu=4, memory=16384)
def sft_trial(run: str = "sft-trial", model: str = "Qwen3.5-0.8B", limit: int = 24, epochs: int = 1,
              history: str = "template", handover: int = 0, families: str = "", family_tokens: int = 60000,
              save_every: int = 0, stop_after: int = 0):
    """The whole training path on a small GPU with the tiny model and a few samples: a test of the code, not a result.

    With --history keep-think --handover 16 it also tests the two newer options, for a few cents. With
    --families all it tests the mix of families; with --save-every 2 --stop-after 4, and then again without
    --stop-after, it tests going on after a job was stopped.
    """
    return run_sft(run, model, "loogle", epochs, 1e-4, 8, 16, 4, 12000, 1, limit, 0, 2, True, history, handover,
                   families, family_tokens, 2, save_every, stop_after)


@app.function(image=train_image, volumes=VOLUMES, gpu=["L40S", "A100-80GB", "H100"], timeout=3600, cpu=8, memory=65536)
def merge(adapter: str, out: str, model: str = "Qwen3.5-9B", family: str = "loogle", holdout_per_kind: int = 1,
          seed: int = 0):
    """Fold a saved adapter (for example sft-loogle-a/epoch-2) into a full model copy named `out`, and check it."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = f"{MODELS_DIR}/{model}"
    n = merge_adapter(model_dir, f"{ADAPTERS_DIR}/{adapter}", f"{MODELS_DIR}/{out}")
    note = {"history": "template", **read_note(f"{ADAPTERS_DIR}/{adapter}.json")}     # no note: trained before notes
    set_template_layout(f"{MODELS_DIR}/{out}", note["history"], note)
    models.commit()
    tok = AutoTokenizer.from_pretrained(model_dir)
    _, _, held, _ = load_samples(tok, model_dir, family, holdout_per_kind, seed, 10**9, note["history"])
    merged = AutoModelForCausalLM.from_pretrained(f"{MODELS_DIR}/{out}", dtype=torch.bfloat16).to("cuda")
    merged.config.use_cache = False
    check = held_out_loss(merged, held)
    print(f"merged {n} matrices into {out}; held-out:", json.dumps(check))
    return check


# --------------------------------------------------------------------------- bringing an adapter home

GGUF_DIR = f"{MODELS_DIR}/gguf"
# llama.cpp's converter scripts, at the same version as the llama.cpp installed on the Mac (build 12359)
convert_image = with_own_code(image.run_commands(
    "git clone --depth 1 --branch v1.0.0 https://github.com/ggml-org/llama.cpp /opt/llama.cpp"))


@app.function(image=convert_image, volumes=VOLUMES, cpu=4, memory=32768, timeout=3600)
def adapter_gguf(adapter: str, model: str = "Qwen3.5-9B", out: str = ""):
    """Convert a saved adapter (for example sft-loogle-a/epoch-3) to the file llama.cpp loads beside its base model."""
    name = out or adapter.replace("/", "-")
    os.makedirs(GGUF_DIR, exist_ok=True)
    target = f"{GGUF_DIR}/{name}-lora-f16.gguf"
    subprocess.run(["python", "/opt/llama.cpp/convert_lora_to_gguf.py", "--base", f"{MODELS_DIR}/{model}",
                    "--outfile", target, "--outtype", "f16", f"{ADAPTERS_DIR}/{adapter}"], check=True)
    print(f"{target}: {os.path.getsize(target) / 1e6:.0f} MB")
    # The note file names the prompt layout the adapter was trained with. `bonsai ask` and loogle_gguf read it
    # from beside the adapter, so the two files travel together. An adapter trained before notes existed used
    # the model's own template.
    note = {"history": "template", "run": adapter.split("/")[0], **read_note(f"{ADAPTERS_DIR}/{adapter}.json")}
    note_path = target.removesuffix(".gguf") + ".json"
    Path(note_path).write_text(json.dumps(note, indent=1))
    print(f"{note_path}: past replies written the {note['history']!r} way")
    print("to bring both home:\n"
          f"  uvx modal volume get rlm9b-models gguf/{name}-lora-f16.gguf ~/.cache/pocket-rlm/adapters/\n"
          f"  uvx modal volume get rlm9b-models gguf/{name}-lora-f16.json ~/.cache/pocket-rlm/adapters/")
    models.commit()
    return target
