"""Talks to the llama.cpp server. The rest of the code only sees this interface."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class ServerError(RuntimeError):
    pass


class Client:
    def __init__(self, base_url: str, timeout: float = 900.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------------ plumbing

    def _get(self, path: str, timeout: float = 5.0) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=timeout) as r:
            return json.loads(r.read())

    def _open(self, path: str, body: dict, timeout: float | None = None):
        req = urllib.request.Request(
            self.base_url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise ServerError(f"{path} failed with HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise ServerError(f"cannot reach the model server at {self.base_url}: {e.reason}") from e

    def _post(self, path: str, body: dict, timeout: float | None = None) -> dict:
        with self._open(path, body, timeout) as r:
            return json.loads(r.read())

    # ------------------------------------------------------------------ server state

    def healthy(self) -> bool:
        try:
            return self._get("/health", timeout=2.0).get("status") == "ok"
        except Exception:  # noqa: BLE001 - any failure means "not ready"
            return False

    def props(self) -> dict:
        return self._get("/props")

    def sleeping(self) -> bool:
        """True when the server has unloaded the model after being idle."""
        try:
            return bool(self.props().get("is_sleeping"))
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------ tokens

    def tokenize(self, text: str) -> list[int]:
        return self._post("/tokenize", {"content": text, "add_special": False, "parse_special": True},
                          timeout=30)["tokens"]

    def count(self, text: str) -> int:
        return len(self.tokenize(text))

    def adapters(self) -> list[dict]:
        """The adapters the server was started with, each with the strength it is applied at."""
        with urllib.request.urlopen(self.base_url + "/lora-adapters", timeout=10) as r:
            return json.loads(r.read())

    def apply_template(self, messages: list[dict], thinking: bool = False) -> str:
        """The prompt text the model's own chat template makes of `messages`, ending ready for a reply."""
        return self._post("/apply-template", {"messages": messages,
                                              "chat_template_kwargs": {"enable_thinking": thinking}},
                          timeout=60)["prompt"]

    # ------------------------------------------------------------------ embeddings

    def embeddings(self, texts: list[str]) -> list[list[float]]:
        """One vector for each text, in the order given (asked of a server that was started for embeddings)."""
        reply = self._post("/v1/embeddings", {"input": texts}, timeout=300)
        return [d["embedding"] for d in sorted(reply["data"], key=lambda d: d["index"])]

    # ------------------------------------------------------------------ generation

    def generate(self, prompt: str, max_tokens: int, sampling: dict | None = None, on_text=None) -> dict:
        """Stream a completion. `on_text` receives each piece of text as it arrives.

        Returns the full text and the numbers the turn log needs. A KeyboardInterrupt while
        streaming closes the connection, which makes the server stop generating, and returns
        what arrived so far with stop = "interrupted".
        """
        body = {"prompt": prompt, "n_predict": max_tokens, "cache_prompt": True, "stream": True}
        body.update(sampling or {})
        started = time.monotonic()
        first_token_at = None
        parts: list[str] = []
        final: dict = {}
        interrupted = False
        response = self._open("/completion", body)
        try:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    obj = json.loads(line[5:])
                except json.JSONDecodeError:
                    continue
                if "error" in obj:
                    raise ServerError(str(obj["error"]))
                piece = obj.get("content") or ""
                if piece:
                    if first_token_at is None:
                        first_token_at = time.monotonic()
                    parts.append(piece)
                    if on_text:
                        on_text(piece)
                if obj.get("stop"):
                    final = obj
        except KeyboardInterrupt:
            interrupted = True
        except (OSError, urllib.error.URLError) as e:  # the server went away mid-reply
            raise ServerError(f"lost the connection to the model server: {e}") from e
        finally:
            response.close()
        wall_ms = (time.monotonic() - started) * 1000
        timings = final.get("timings") or {}
        return {
            "text": "".join(parts),
            "stop": "interrupted" if interrupted else (final.get("stop_type") or "unknown"),
            "prompt_tokens": final.get("tokens_evaluated"),
            "read_tokens": timings.get("prompt_n"),
            "reused_tokens": timings.get("cache_n"),
            "read_ms": timings.get("prompt_ms"),
            "reply_tokens": timings.get("predicted_n"),
            "reply_ms": timings.get("predicted_ms"),
            "first_token_ms": (first_token_at - started) * 1000 if first_token_at else None,
            "wall_ms": wall_ms,
        }

    def warm(self, prompt: str, slot: int | None = None) -> dict:
        """Read a prompt into the server's cache without wanting a reply.

        llama.cpp still produces one token; it is ignored and costs a 4-token rewind next time.
        `slot` names the server slot to read it into; without it the server chooses.
        """
        body = {"prompt": prompt, "n_predict": 0, "cache_prompt": True}
        if slot is not None:
            body["id_slot"] = slot
        r = self._post("/completion", body)
        timings = r.get("timings") or {}
        return {"prompt_tokens": r.get("tokens_evaluated"), "read_tokens": timings.get("prompt_n"),
                "reused_tokens": timings.get("cache_n"), "read_ms": timings.get("prompt_ms")}

    # ------------------------------------------------------------------ what a slot has read, to a file and back

    def save_slot(self, filename: str, slot: int = 0) -> dict:
        """Write what the slot holds to `filename` in the folder the server was started with (--slot-save-path).

        A server started without that folder answers 501, which comes out as a ServerError like any other."""
        r = self._post(f"/slots/{slot}?action=save", {"filename": filename}, timeout=120)
        return {"tokens": r.get("n_saved"), "bytes": r.get("n_written"), "ms": (r.get("timings") or {}).get("save_ms")}

    def restore_slot(self, filename: str, slot: int = 0) -> dict:
        """Put what `filename` holds into the slot, in place of what it held. This wakes a server that let
        its model go while idle. A missing or unusable file is a ServerError."""
        r = self._post(f"/slots/{slot}?action=restore", {"filename": filename}, timeout=180)
        return {"tokens": r.get("n_restored"), "bytes": r.get("n_read"), "ms": (r.get("timings") or {}).get("restore_ms")}
