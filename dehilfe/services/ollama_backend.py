"""Ollama (llama.cpp) inference backend for the shared instruct LLM.

DeHilfe runs its own private Ollama server (prebuilt binary downloaded by `scripts/sync_external.py` into
`.cache/ollama/`, MIT license) so no system install or root rights are needed. Compared with Hugging Face
`generate` it uses fused CUDA kernels and continuous batching: a 4B Q4_K_M model runs several times faster, and
parallel requests are decoded together in separate slots.

Set `DEHILFE_OLLAMA_URL` to use an already running Ollama instead of spawning one.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import signal
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OLLAMA_DIR = REPO_ROOT / ".cache" / "ollama"
OLLAMA_BIN = OLLAMA_DIR / "bin" / "ollama"
OLLAMA_MODELS_DIR = OLLAMA_DIR / "models"
DEFAULT_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DEFAULT_PORT = 11435
PARALLEL_SLOTS = 6
# One context size for every request: Ollama reloads the model when num_ctx changes.
NUM_CTX = 1536


def ollama_model_name() -> str:
    return os.environ.get("DEHILFE_OLLAMA_MODEL", "").strip() or DEFAULT_MODEL


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _owner_file(port: int) -> Path:
    """Records which DeHilfe process started the private server on `port`."""
    return OLLAMA_DIR / f"owner-{port}.json"


def _port_process_pids(port: int) -> list[int]:
    """Server and runner processes of DeHilfe's private Ollama, identified by executable and OLLAMA_HOST port."""
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return []
    marker = f"OLLAMA_HOST=127.0.0.1:{port}".encode()
    pids: list[int] = []
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            exe = os.readlink(entry / "exe")
            environ = (entry / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if exe.startswith(f"{OLLAMA_DIR}{os.sep}") and marker in environ:
            pids.append(int(entry.name))
    return pids


def _terminate_port_processes(port: int, grace_s: float = 5.0) -> None:
    pids = _port_process_pids(port)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and any(_pid_alive(pid) for pid in pids):
        time.sleep(0.2)
    for pid in pids:
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _owner_alive(port: int) -> bool:
    """True if the server on `port` is owned by this process or by a DeHilfe process that is still running."""
    try:
        owner_pid = int(json.loads(_owner_file(port).read_text(encoding="utf-8"))["owner_pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return owner_pid == os.getpid() or _pid_alive(owner_pid)


def _write_owner(port: int, server_pid: int) -> None:
    _owner_file(port).write_text(
        json.dumps({"server_pid": server_pid, "owner_pid": os.getpid()}), encoding="utf-8"
    )


def _clear_owner(port: int) -> None:
    try:
        if json.loads(_owner_file(port).read_text(encoding="utf-8")).get("owner_pid") == os.getpid():
            _owner_file(port).unlink()
    except (OSError, ValueError, AttributeError):
        pass


class OllamaServer:
    """Finds or spawns the Ollama server and makes sure the model is present."""

    def __init__(self) -> None:
        external = os.environ.get("DEHILFE_OLLAMA_URL", "").strip().rstrip("/")
        self.external = bool(external)
        port = int(os.environ.get("DEHILFE_OLLAMA_PORT", DEFAULT_PORT))
        self.url = external or f"http://127.0.0.1:{port}"
        self.port = port
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def is_up(self) -> bool:
        try:
            _http_json(f"{self.url}/api/version", timeout=1.5)
            return True
        except Exception:
            return False

    def has_model(self, name: str) -> bool:
        try:
            tags = _http_json(f"{self.url}/api/tags", timeout=5)
        except Exception:
            return False
        have = {m.get("name", "") for m in tags.get("models", [])} | {m.get("model", "") for m in tags.get("models", [])}
        return name in have or f"{name}:latest" in have

    def ensure_running(self) -> bool:
        with self._lock:
            if self.external:
                return self.is_up()
            if self.is_up():
                if _owner_alive(self.port):
                    return True  # shared with this or another running DeHilfe process
                _terminate_port_processes(self.port)  # orphan left by a DeHilfe process that was killed
            if not OLLAMA_BIN.is_file():
                return False
            OLLAMA_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                "OLLAMA_HOST": f"127.0.0.1:{self.port}",
                "OLLAMA_MODELS": str(OLLAMA_MODELS_DIR),
                "OLLAMA_NUM_PARALLEL": str(PARALLEL_SLOTS),
                "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_KEEP_ALIVE": "24h",
                "OLLAMA_FLASH_ATTENTION": "1",
                "OLLAMA_KV_CACHE_TYPE": "q8_0",
                "OLLAMA_NOPRUNE": "1",
            }
            log = open(OLLAMA_DIR / "server.log", "ab")  # noqa: SIM115 - kept open for the server's lifetime
            # Same process group as the app (no new session): the server also stops when the terminal closes.
            self._proc = subprocess.Popen(
                [str(OLLAMA_BIN), "serve"], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log
            )
            _write_owner(self.port, self._proc.pid)
            atexit.register(self.stop)
            for _ in range(60):
                if self.is_up():
                    return True
                if self._proc.poll() is not None:
                    _clear_owner(self.port)
                    return False
                time.sleep(0.5)
            return False  # still starting: keep ownership, stop() cleans it up at exit

    def stop(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            _clear_owner(self.port)

    def pull(self, name: str) -> None:
        req = urllib.request.Request(
            f"{self.url}/api/pull",
            data=json.dumps({"model": name, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        last = ""
        with urllib.request.urlopen(req, timeout=3600) as resp:
            for line in resp:
                status = json.loads(line.decode("utf-8")).get("status", "")
                if status != last:
                    print(f"[ollama pull {name}] {status}", flush=True)
                    last = status


class OllamaBackend:
    """Same two operations as the transformers backend: `chat_batch` and `yes_probability`."""

    def __init__(self, server: OllamaServer, model: str) -> None:
        self.server = server
        self.model = model
        self.pool = ThreadPoolExecutor(max_workers=PARALLEL_SLOTS, thread_name_prefix="ollama")

    @classmethod
    def try_create(cls) -> OllamaBackend | None:
        server = OllamaServer()
        model = ollama_model_name()
        if not server.ensure_running() or not server.has_model(model):
            return None
        return cls(server, model)

    def _chat(self, messages: list[dict[str, str]], options: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "24h",
            "options": {"num_ctx": NUM_CTX, **options},
        }
        if extra:
            payload.update(extra)
        return _http_json(f"{self.server.url}/api/chat", payload, timeout=300)

    def chat_batch(self, conversations: list[list[dict[str, str]]], max_new_tokens: int, temperature: float) -> list[str]:
        options: dict[str, Any] = {"num_predict": max_new_tokens, "temperature": temperature}
        if temperature > 0:
            options["top_p"] = 0.9
        futures = [self.pool.submit(self._chat, conv, options) for conv in conversations]
        return [f.result().get("message", {}).get("content", "").strip() for f in futures]

    def yes_probability(self, conversations: list[list[dict[str, str]]]) -> list[float]:
        """P('Ja') vs P('Nein') of the first answer token, from the server's top log-probabilities."""
        options = {"num_predict": 1, "temperature": 0}
        extra = {"logprobs": True, "top_logprobs": 20}
        futures = [self.pool.submit(self._chat, conv, options, extra) for conv in conversations]
        return [self._yes_from_response(f.result()) for f in futures]

    @staticmethod
    def _yes_from_response(resp: dict[str, Any]) -> float:
        entries = resp.get("logprobs") or []
        if not entries:  # server without logprobs: fall back to the literal answer
            return 1.0 if resp.get("message", {}).get("content", "").strip().lower().startswith("ja") else 0.0
        yes = no = 0.0
        for cand in entries[0].get("top_logprobs", []):
            tok = str(cand.get("token", "")).strip().lower()
            if tok == "ja":
                yes += math.exp(float(cand["logprob"]))
            elif tok in ("nein", "ne"):  # the tokenizer splits "Nein" into "Ne" + "in"
                no += math.exp(float(cand["logprob"]))
        total = yes + no
        return yes / total if total > 0 else 0.0
