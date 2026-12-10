#!/usr/bin/env python3
"""Synchronize GitHub Copilot Cloud Session lookup identifiers into .github/copilot-sessions.json.

This intentionally stores ONLY structured cloud lookup identifiers (sdk_session_id, ahp_session_uri,
repository, branch, git HEAD commit, timestamps) — never static prose summaries — so VS Code GitHub
Copilot queries its true cloud session database (session_store_sql(source='cloud') and
get_session_context) via the protocol in .github/copilot-instructions.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_SLUG = "edaschau/DeHilfe"


def _git_output(repo_root: Path, *args: str) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            val = res.stdout.strip()
            return val or None
    except OSError:
        pass
    return None


def _parse_simple_yaml(yaml_path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not yaml_path.is_file():
        return data
    for raw_line in yaml_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw_line or raw_line.startswith((" ", "\t", "-")):
            continue
        if ":" in raw_line:
            key, val = raw_line.split(":", 1)
            val = val.strip()
            if val not in ("|-", "|", ">", ">-"):
                data[key.strip()] = val.strip("'\"")
    return data


def _collect_local_sdk_sessions(repo_root: Path) -> dict[str, dict[str, Any]]:
    discovered: dict[str, dict[str, Any]] = {}
    repo_str = str(repo_root.resolve())
    copilot_dir = Path.home() / ".copilot"

    # 1. Inspect ~/.copilot/session-store.db (read-only) for matching cwd or repository
    store_db = copilot_dir / "session-store.db"
    if store_db.is_file():
        try:
            uri = f"file:{store_db}?mode=ro"
            with sqlite3.connect(uri, uri=True, timeout=2.0) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT id, cwd, repository, branch, created_at, updated_at
                    FROM sessions
                    WHERE cwd = ? OR repository = ?
                    ORDER BY updated_at DESC
                    """,
                    (repo_str, REPO_SLUG),
                ).fetchall()
                for row in rows:
                    sid = row["id"]
                    if not sid:
                        continue
                    ckpt_count = 0
                    try:
                        ckpt_row = conn.execute(
                            "SELECT COUNT(*) AS c FROM checkpoints WHERE session_id = ?",
                            (sid,),
                        ).fetchone()
                        if ckpt_row:
                            ckpt_count = int(ckpt_row["c"])
                    except sqlite3.Error:
                        pass
                    discovered[sid] = {
                        "sdk_session_id": sid,
                        "repository": row["repository"] or REPO_SLUG,
                        "recorded_branch": row["branch"],
                        "created_at": row["created_at"],
                        "updated_at": row["updated_at"],
                        "checkpoint_count": ckpt_count,
                        "cloud_query_table": "sessions",
                    }
        except sqlite3.Error:
            pass

    # 2. Inspect ~/.copilot/session-state/*/workspace.yaml for active sessions not yet flushed
    state_root = copilot_dir / "session-state"
    if state_root.is_dir():
        for ws_yaml in state_root.glob("*/workspace.yaml"):
            meta = _parse_simple_yaml(ws_yaml)
            sid = meta.get("id")
            cwd = meta.get("cwd")
            if not sid or cwd != repo_str:
                continue
            ckpt_dir = ws_yaml.parent / "checkpoints"
            ckpt_files = list(ckpt_dir.glob("*.md")) if ckpt_dir.is_dir() else []
            ckpt_count = max(0, len([p for p in ckpt_files if p.name != "index.md"]))
            entry = discovered.setdefault(
                sid,
                {
                    "sdk_session_id": sid,
                    "repository": REPO_SLUG,
                    "cloud_query_table": "sessions",
                },
            )
            entry["client_name"] = meta.get("client_name", "vscode-agent-host")
            entry["created_at"] = entry.get("created_at") or meta.get("created_at")
            entry["updated_at"] = meta.get("updated_at") or entry.get("updated_at")
            entry["checkpoint_count"] = max(int(entry.get("checkpoint_count", 0)), ckpt_count)

    return discovered


def sync_sessions(
    repo_root: Path,
    ahp_session_uri: str | None = None,
    explicit_sdk_id: str | None = None,
) -> Path:
    out_path = repo_root / ".github" / "copilot-sessions.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_sessions: dict[str, dict[str, Any]] = {}
    if out_path.is_file():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            for item in payload.get("sessions", []):
                sid = item.get("sdk_session_id")
                if sid:
                    existing_sessions[sid] = item
        except (json.JSONDecodeError, OSError):
            pass

    branch = _git_output(repo_root, "rev-parse", "--abbrev-ref", "HEAD") or "main"
    head_commit = _git_output(repo_root, "rev-parse", "HEAD")

    local_sessions = _collect_local_sdk_sessions(repo_root)
    if explicit_sdk_id and explicit_sdk_id not in local_sessions:
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        local_sessions[explicit_sdk_id] = {
            "sdk_session_id": explicit_sdk_id,
            "repository": REPO_SLUG,
            "created_at": now_iso,
            "updated_at": now_iso,
            "checkpoint_count": 0,
            "cloud_query_table": "sessions",
        }

    for sid, fresh in local_sessions.items():
        merged = {**existing_sessions.get(sid, {}), **fresh}
        merged["git_branch"] = branch
        if head_commit:
            commits = list(merged.get("linked_commits", []))
            if head_commit not in commits:
                commits.append(head_commit)
            merged["linked_commits"] = commits[-20:]
            merged["last_head_commit"] = head_commit
        if ahp_session_uri and (explicit_sdk_id in (None, sid)):
            merged["ahp_session_uri"] = ahp_session_uri
            merged["open_link"] = ahp_session_uri.replace(
                "ahp-session:/", "agent-host-session://ahp-session/"
            )
        existing_sessions[sid] = merged

    ordered = sorted(
        existing_sessions.values(),
        key=lambda x: (x.get("updated_at") or "", x.get("sdk_session_id") or ""),
        reverse=True,
    )

    sid_sql_list = ", ".join(f"'{s['sdk_session_id']}'" for s in ordered[:25]) or "''"
    document = {
        "schema_version": 1,
        "repository": REPO_SLUG,
        "cloud_memory_protocol": {
            "tool": "session_store_sql",
            "source": "cloud",
            "description": (
                "True cloud recall keys for VS Code GitHub Copilot. Query sessions, checkpoints, "
                "turns, and session_refs in the cloud DuckDB store using repository or sdk_session_id."
            ),
            "bootstrap_sql": (
                f"SELECT id, task_id, branch, summary, created_at, updated_at "
                f"FROM sessions "
                f"WHERE repository = '{REPO_SLUG}' OR id IN ({sid_sql_list}) "
                f"ORDER BY updated_at DESC LIMIT 20"
            ),
        },
        "sessions": ordered,
    }

    serialized = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    if not out_path.is_file() or out_path.read_text(encoding="utf-8") != serialized:
        out_path.write_text(serialized, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Copilot cloud session lookup metadata.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--ahp-session",
        type=str,
        default=os.environ.get("COPILOT_AHP_SESSION"),
        help="Optional VS Code Agent Host session URI (e.g. ahp-session:/...)",
    )
    parser.add_argument(
        "--sdk-session-id",
        type=str,
        default=os.environ.get("COPILOT_SDK_SESSION_ID"),
    )
    args = parser.parse_args()
    out = sync_sessions(args.repo_root.resolve(), args.ahp_session, args.sdk_session_id)
    print(f"[copilot-sync] Updated {out}")


if __name__ == "__main__":
    main()
