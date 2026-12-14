"""Shared local instruction-tuned LLM used for whole-sentence case adaptation and Grammarly/DeepL-style rewrites.

Backends, fastest first (default VRAM budget ~5.5 GB so the app also runs on small GPUs):
  1. Ollama / llama.cpp (`ollama_backend.py`): `qwen3:4b-instruct-2507-q4_K_M` (Apache-2.0, ~2.5 GB) with fused
     kernels and parallel slots – several times faster than Hugging Face `generate`.
  2. Hugging Face transformers: `Qwen/Qwen3-4B-Instruct-2507` in 4-bit NF4 via bitsandbytes (~3 GB).
  3. Fallback `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, ~3.1 GB fp16 on CUDA, otherwise CPU).
`DEHILFE_LLM_BACKEND=auto|ollama|transformers` forces a backend; `DEHILFE_REWRITE_MODEL=<hf_id>` overrides the
transformers model (quantized to 4-bit on CUDA when `DEHILFE_REWRITE_4BIT=1`).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_CACHE_DIR = REPO_ROOT / ".cache" / "huggingface"
HF_HUB_CACHE = HF_CACHE_DIR / "hub"
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from dehilfe.services.ollama_backend import OllamaBackend  # noqa: E402

PREFERRED_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
FALLBACK_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PREFERRED_MIN_FREE_GB = 3.6
FALLBACK_MIN_FREE_GB = 3.4


def _free_vram_gb() -> float | None:
    if not torch.cuda.is_available():
        return None
    try:
        free_bytes, _total = torch.cuda.mem_get_info()
        return free_bytes / 1024**3
    except Exception:
        return None


def _http_json_get(url: str) -> dict[str, Any]:
    import json
    import urllib.request

    with urllib.request.urlopen(url, timeout=2) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _bitsandbytes_available() -> bool:
    try:
        import bitsandbytes  # noqa: F401

        return True
    except Exception:
        return False


class InstructLLM:
    def __init__(self) -> None:
        self.model_id: str = ""
        self.quantization: str = "none"
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.vram_gb: float = 0.0
        self.backend: str = ""
        self._loaded = False
        self._ollama: OllamaBackend | None = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _load_tokenizer(model_id: str, local_only: bool) -> Any:
        return AutoTokenizer.from_pretrained(
            model_id, cache_dir=str(HF_HUB_CACHE), local_files_only=local_only, padding_side="left"
        )

    def _load_4bit(self, model_id: str) -> tuple[Any, Any]:
        from transformers import BitsAndBytesConfig

        tok = self._load_tokenizer(model_id, local_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=str(HF_HUB_CACHE),
            local_files_only=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": 0},
            low_cpu_mem_usage=True,
            use_kernels=False,  # no Hub kernels: they need triton + a C compiler and download remote code
        )
        return tok, mdl

    def _load_plain(self, model_id: str) -> tuple[Any, Any]:
        free = _free_vram_gb()
        use_cuda = free is not None and free >= FALLBACK_MIN_FREE_GB
        dtype = torch.float16 if use_cuda else torch.float32

        def _pair(local_only: bool) -> tuple[Any, Any]:
            t = self._load_tokenizer(model_id, local_only)
            m = AutoModelForCausalLM.from_pretrained(
                model_id,
                cache_dir=str(HF_HUB_CACHE),
                local_files_only=local_only,
                dtype=dtype,
                low_cpu_mem_usage=True,
                use_kernels=False,
            )
            return t, m

        try:
            tok, mdl = _pair(True)
        except Exception:
            tok, mdl = _pair(False)
        try:
            mdl = mdl.to("cuda" if use_cuda else "cpu")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            use_cuda = False
            mdl = mdl.to(dtype=torch.float32, device="cpu")
        self.device = "cuda" if use_cuda else "cpu"
        self.quantization = "fp16" if use_cuda else "fp32"
        return tok, mdl

    def _try_ollama(self) -> bool:
        if os.environ.get("DEHILFE_LLM_BACKEND", "auto").lower() == "transformers":
            return False
        backend = OllamaBackend.try_create()
        if backend is None:
            return False
        try:
            # Load the weights and warm every parallel slot now (first use of each slot is slow), so the first
            # real request is fast. The prompt is long enough to compile the batch shapes actually used later.
            warm = [[{"role": "user", "content": "Hallo, wie geht es dir heute? " * 8}]] * 6
            backend.chat_batch(warm, max_new_tokens=4, temperature=0.0)
            backend.yes_probability(warm[:2])
        except Exception:
            return False
        self._ollama = backend
        self.backend = "ollama"
        self.model_id = backend.model
        self.quantization = "gguf " + backend.model.rsplit("-", 1)[-1]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return True

    def _fall_back_to_transformers(self) -> None:
        """Ollama died or failed mid-request: continue in-process so the feature keeps working."""
        with self._lock:
            self._ollama = None
            self._loaded = False
        os.environ["DEHILFE_LLM_BACKEND"] = "transformers"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if self._try_ollama():
                self._loaded = True
                return
            HF_HUB_CACHE.mkdir(parents=True, exist_ok=True)
            override = os.environ.get("DEHILFE_REWRITE_MODEL", "").strip()
            free = _free_vram_gb()
            tok = mdl = None
            model_id = ""

            can_4bit = free is not None and _bitsandbytes_available()
            if override:
                model_id = override
                if can_4bit and os.environ.get("DEHILFE_REWRITE_4BIT", "1") == "1":
                    tok, mdl = self._load_4bit(model_id)
                    self.device, self.quantization = "cuda", "nf4"
                else:
                    tok, mdl = self._load_plain(model_id)
            else:
                if can_4bit and free >= PREFERRED_MIN_FREE_GB:
                    try:
                        tok, mdl = self._load_4bit(PREFERRED_MODEL)
                        model_id = PREFERRED_MODEL
                        self.device, self.quantization = "cuda", "nf4"
                    except Exception:
                        tok = mdl = None  # not cached yet or load failure -> fall back
                if mdl is None:
                    model_id = FALLBACK_MODEL
                    tok, mdl = self._load_plain(FALLBACK_MODEL)

            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl.eval()
            self.model_id = model_id
            self._tokenizer = tok
            self._model = mdl
            self.backend = "transformers"
            if self.device == "cuda":
                self.vram_gb = round(torch.cuda.memory_allocated() / 1024**3, 2)
            self._loaded = True

    @property
    def can_judge(self) -> bool:
        """The yes/no judge is only trusted with the larger model, not with the 1.5B fallback."""
        return bool(self.model_id) and self.model_id != FALLBACK_MODEL

    def info(self) -> dict[str, Any]:
        vram = self.vram_gb
        if self._ollama is not None:
            try:
                ps = _http_json_get(f"{self._ollama.server.url}/api/ps")
                vram = round(sum(m.get("size_vram", 0) for m in ps.get("models", [])) / 1024**3, 2)
            except Exception:
                pass
        return {
            "model": self.model_id or None,
            "backend": self.backend or None,
            "quantization": self.quantization,
            "device": self.device,
            "vram_gb": vram,
        }

    # ------------------------------------------------------------------ inference
    def chat_batch(
        self,
        conversations: list[list[dict[str, str]]],
        max_new_tokens: int = 80,
        temperature: float = 0.0,
    ) -> list[str]:
        """Run several chat conversations as one padded batch; returns the raw assistant text for each."""
        if not conversations:
            return []
        self._ensure_loaded()
        if self._ollama is not None:
            try:
                return self._ollama.chat_batch(conversations, max_new_tokens, temperature)
            except Exception:
                self._fall_back_to_transformers()
                self._ensure_loaded()
        tok = self._tokenizer
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
        sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": sample}
        if sample:
            gen_kwargs.update(temperature=temperature, top_p=0.9)
        # one request at a time: the shared model/GPU state is not safe for concurrent generate()
        with self._lock, torch.inference_mode():
            enc = tok(prompts, return_tensors="pt", padding=True).to(self._model.device)
            out = self._model.generate(
                **enc,
                pad_token_id=int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
                **gen_kwargs,
            )
        in_len = enc["input_ids"].shape[1]
        return [tok.decode(row[in_len:], skip_special_tokens=True).strip() for row in out]

    def yes_probability(self, conversations: list[list[dict[str, str]]]) -> list[float]:
        """P('Ja') vs P('Nein') for the first answer token of each conversation (one forward pass, no sampling)."""
        if not conversations:
            return []
        self._ensure_loaded()
        if self._ollama is not None:
            try:
                return self._ollama.yes_probability(conversations)
            except Exception:
                self._fall_back_to_transformers()
                self._ensure_loaded()
        tok = self._tokenizer

        def _ids(words: list[str]) -> list[int]:
            ids = []
            for w in words:
                enc = tok.encode(w, add_special_tokens=False)
                if enc:
                    ids.append(enc[0])
            return list(dict.fromkeys(ids))

        yes_ids, no_ids = _ids(["Ja", "ja", " Ja"]), _ids(["Nein", "nein", " Nein"])
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
        with self._lock, torch.inference_mode():
            enc = tok(prompts, return_tensors="pt", padding=True).to(self._model.device)
            logits = self._model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(logp[:, yes_ids], dim=-1)
        no = torch.logsumexp(logp[:, no_ids], dim=-1)
        return torch.sigmoid(yes - no).tolist()

    def judge_sentences(self, pairs: list[tuple[str, str]]) -> list[float]:
        """P(candidate is grammatical, natural and says the same as the original) for each (original, candidate)."""
        convs = [
            [
                {"role": "system", "content": "Du bist ein strenger deutscher Sprachprüfer."},
                {
                    "role": "user",
                    "content": (
                        f"Originalsatz: {orig}\nNeuer Satz: {cand}\n\n"
                        "Ist der neue Satz grammatisch korrekt (Kasus, Wortstellung, Verb) und natürlich, und sagt er "
                        "inhaltlich dasselbe wie der Originalsatz (gleiche Personen und gleiche Rollen: wer tut was "
                        "mit wem)? Antworte nur mit Ja oder Nein."
                    ),
                },
            ]
            for orig, cand in pairs
        ]
        return self.yes_probability(convs)
