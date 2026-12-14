#!/usr/bin/env python3
"""Bootstrap and verify external vendor packages, NLP models, LanguageTool, and SQLite lexicon.

Invoked automatically by ./pull.sh based on external/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> None:
    print(f"[external-sync] $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def ensure_vendor_packages(repo_root: Path, manifest: dict) -> None:
    pip_bin = str(repo_root / ".venv" / "bin" / "pip")
    for pkg in manifest.get("vendor_python_packages", []):
        pkg_path = repo_root / pkg["path"]
        if not pkg_path.exists():
            raise RuntimeError(f"Missing vendor submodule directory: {pkg_path}")
        pip_args = list(pkg.get("pip_args", ["-e"]))
        _run([pip_bin, "install", *pip_args, str(pkg_path)], cwd=repo_root)


def ensure_spacy_model(repo_root: Path, model_name: str) -> None:
    py_bin = str(repo_root / ".venv" / "bin" / "python")
    check = subprocess.run(
        [py_bin, "-c", f"import spacy; spacy.load({model_name!r})"],
        cwd=repo_root,
        capture_output=True,
    )
    if check.returncode != 0:
        _run([py_bin, "-m", "spacy", "download", model_name], cwd=repo_root)
    else:
        print(f"[external-sync] spaCy model '{model_name}' already installed.")


def ensure_stanza_model(repo_root: Path, lang: str, processors: str, cache_dir: Path) -> None:
    stanza_dir = cache_dir / "stanza"
    stanza_dir.mkdir(parents=True, exist_ok=True)
    marker = stanza_dir / f".ready_{lang}"
    if marker.is_file():
        print(f"[external-sync] Stanza '{lang}' resources already cached at {stanza_dir}.")
        return
    py_bin = str(repo_root / ".venv" / "bin" / "python")
    code = (
        "import stanza; "
        f"stanza.download({lang!r}, model_dir={str(stanza_dir)!r}, "
        f"processors={processors!r}, verbose=False)"
    )
    _run([py_bin, "-c", code], cwd=repo_root)
    marker.write_text("ok\n", encoding="utf-8")


def ensure_hf_models(repo_root: Path, hf_models: list[dict], cache_dir: Path) -> None:
    hf_dir = cache_dir / "huggingface"
    hf_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HOME": str(hf_dir)}
    py_bin = str(repo_root / ".venv" / "bin" / "python")
    for spec in hf_models:
        model_id = spec["id"]
        role = spec.get("role", "")
        safe_key = model_id.replace("/", "__")
        marker = hf_dir / f".ready_{safe_key}"
        if marker.is_file():
            print(f"[external-sync] HuggingFace model '{model_id}' already cached.")
            continue
        if role == "instruct_rewriter_4bit":
            # Only downloaded here; DeHilfe quantizes it to 4-bit NF4 (~3 GB VRAM) when loading on CUDA
            code = (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download({model_id!r}, cache_dir={str(hf_dir / 'hub')!r})"
            )
            _run([py_bin, "-c", code], cwd=repo_root, env={**env, "HF_HUB_DISABLE_XET": "1"})
            marker.write_text("ok\n", encoding="utf-8")
            continue
        if role == "sentence_embedding":
            code = (
                "from sentence_transformers import SentenceTransformer; "
                f"SentenceTransformer({model_id!r}, cache_folder={str(hf_dir / 'hub')!r})"
            )
        elif role == "seq2seq_fast_mt":
            code = (
                "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; "
                f"AutoTokenizer.from_pretrained({model_id!r}); "
                f"AutoModelForSeq2SeqLM.from_pretrained({model_id!r})"
            )
        else:
            loader = "AutoModelForCausalLM" if role in ("causal_lm_ranker", "instruct_case_rewriter") else "AutoModelForMaskedLM"
            code = (
                f"from transformers import AutoTokenizer, {loader}; "
                f"AutoTokenizer.from_pretrained({model_id!r}); "
                f"{loader}.from_pretrained({model_id!r})"
            )
        _run([py_bin, "-c", code], cwd=repo_root, env=env)
        marker.write_text("ok\n", encoding="utf-8")


def ensure_ollama(repo_root: Path, spec: dict, cache_dir: Path) -> None:
    """Private Ollama (llama.cpp) install in .cache/ollama (no root needed) + the GGUF model used by DeHilfe."""
    import tarfile
    import urllib.request

    ollama_dir = cache_dir / "ollama"
    ollama_dir.mkdir(parents=True, exist_ok=True)
    bin_path = ollama_dir / "bin" / "ollama"
    version_marker = ollama_dir / f".ready_{spec['version']}"
    if not (bin_path.is_file() and version_marker.is_file()):
        archive = ollama_dir / "ollama-linux-amd64.tar.zst"
        print(f"[external-sync] Downloading Ollama {spec['version']} ...")
        urllib.request.urlretrieve(spec["url"], archive)
        with tarfile.open(archive, "r:zst") as tar:  # Python 3.14+ supports zstd natively
            tar.extractall(ollama_dir)
        archive.unlink(missing_ok=True)
        version_marker.write_text("ok\n", encoding="utf-8")
    model = spec["model"]
    code = (
        "from dehilfe.services.ollama_backend import OllamaServer; "
        "s = OllamaServer(); "
        "assert s.ensure_running(), 'could not start the private Ollama server'; "
        f"None if s.has_model({model!r}) else s.pull({model!r}); "
        "s.stop()"
    )
    _run([str(repo_root / ".venv" / "bin" / "python"), "-c", code], cwd=repo_root, env={**os.environ, "DEHILFE_OLLAMA_MODEL": model})


def ensure_languagetool(repo_root: Path, lang: str, cache_dir: Path) -> None:
    lt_dir = cache_dir / "languagetool"
    lt_dir.mkdir(parents=True, exist_ok=True)
    marker = lt_dir / ".ready_lt"
    if marker.is_file():
        print(f"[external-sync] LanguageTool local server JAR already cached at {lt_dir}.")
        return
    env = {**os.environ, "LTP_PATH": str(lt_dir)}
    py_bin = str(repo_root / ".venv" / "bin" / "python")
    code = (
        "import language_tool_python; "
        f"lt = language_tool_python.LanguageTool({lang!r}); "
        "lt.check('Hallo Welt.'); "
        "lt.close()"
    )
    _run([py_bin, "-c", code], cwd=repo_root, env=env)
    marker.write_text("ok\n", encoding="utf-8")


def ensure_lexicon_db(repo_root: Path) -> None:
    lex_db = repo_root / "data" / "lexicon.db"
    builder = repo_root / "scripts" / "build_lexicon.py"
    # Check it's a real SQLite header, not an unpulled LFS pointer or missing file
    if lex_db.is_file() and lex_db.stat().st_size > 32768:
        with lex_db.open("rb") as fh:
            header = fh.read(16)
        if header.startswith(b"SQLite format 3"):
            print(f"[external-sync] SQLite lexicon ready ({lex_db.stat().st_size // 1024} KB).")
            return
    if builder.is_file():
        py_bin = str(repo_root / ".venv" / "bin" / "python")
        _run([py_bin, str(builder)], cwd=repo_root)


def ensure_english_index(repo_root: Path) -> None:
    """Build the multilingual embedding index over the lexicon once (cached in .cache/english_match/)."""
    py_bin = str(repo_root / ".venv" / "bin" / "python")
    _run([py_bin, "-m", "dehilfe.services.english_matcher"], cwd=repo_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync DeHilfe external vendor/model assets.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip-models", action="store_true", help="Only sync vendor Python packages.")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    manifest_path = repo_root / "external" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache_dir = repo_root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ensure_vendor_packages(repo_root, manifest)
    if not args.skip_models:
        rt = manifest.get("runtime_models", {})
        if rt.get("spacy_model"):
            ensure_spacy_model(repo_root, rt["spacy_model"])
        if rt.get("stanza_lang"):
            ensure_stanza_model(
                repo_root,
                rt["stanza_lang"],
                rt.get("stanza_processors", "tokenize,mwt,pos,lemma,depparse"),
                cache_dir,
            )
        if rt.get("huggingface_models"):
            ensure_hf_models(repo_root, rt["huggingface_models"], cache_dir)
        if rt.get("ollama"):
            ensure_ollama(repo_root, rt["ollama"], cache_dir)
        if rt.get("languagetool_lang"):
            ensure_languagetool(repo_root, rt["languagetool_lang"], cache_dir)
        ensure_lexicon_db(repo_root)
        ensure_english_index(repo_root)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[external-sync] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
