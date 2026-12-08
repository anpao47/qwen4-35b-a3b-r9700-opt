#!/usr/bin/env python3
"""Reusable Parallel Test-Time Scaling (TTS), Adaptive Escalation, Multi-File Repo Sandbox & CodeT Helper for Hermes.

Works directly against any OpenAI-compatible local `llama-server` endpoint
(default `http://127.0.0.1:8080/v1`) serving Qwen4-35B-A3B (`qwen4_opt18_t1_mtp1207`,
`qwen4_opt18_hybrid_t1_v22`, `qwen4_opt18_udq4_4x32k`, `qwen4_opt18_iq3s_4x64k`) with
per-request `reasoning_budget` (Patch 0053) and optional per-request `loop_depth` (Patch 0063).

Modes:
  1. `code`: Parallel Best-of-K coding solver (default K=2) with:
     - `--escalate`: Adaptive `1x Fast T=1 -> Kx Parallel Repair` (returns in 1.0x wall time on Stage-0 pass;
       on Stage-0 failure dispatches K parallel candidates via `--escalate-mix repair|hybrid`).
     - `--escalate-t3`: Optional Stage-2 structured `v2.2 T=3+CD` (`omega=0.20`) bug-fix pass on persistent failure
       (zero-restart on `qwen4_opt18_hybrid_t1_v22` or `qwen4_opt18_v22_t3_2x64k`).
     - `--repair`: Stage-2 stderr-guided parallel BoK repair on 0-pass.
     - `--codet`: Fast `T=1` self-generated edge-case assert cross-voting when >=2 pass.
     - `--repo-dir <path>`: Workspace-aware multi-file repository mode using isolated temporary
       `git worktree` (or clean snapshot) sandboxes with guaranteed zero-dirtying rollback on failure
       and verified patch application (or `--out-patch`).
  2. `code-repair`: Alias for `code --repair` (add `--escalate` for adaptive `1x -> 2x Repair`,
     or `--codet` for edge-case cross-voting).
  3. `code-codet`: Alias for `code --codet` (parallel Best-of-K + CodeT self-test cross-voting).
  4. `math`: Parallel Best-of-K math solver (`T=1` default) with self-consistency majority voting
     on `\\boxed{...}` final answers (median-length tie-break).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_BASE_URL = os.environ.get("HERMES_LLM_BASE_URL", "http://127.0.0.1:8080/v1")
DEFAULT_API_KEY_FILE = Path.home() / ".config/disiri-llama/api.key"
DEFAULT_BUDGET_MSG = "\nI need to wrap up my reasoning now and output the final complete solution.\n"


def resolve_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    if explicit_key:
        return explicit_key.strip()
    env_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DISIRI_API_KEY")
    if env_key:
        return env_key.strip()
    if DEFAULT_API_KEY_FILE.exists():
        try:
            return DEFAULT_API_KEY_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            return None
    return None


def extract_code_block(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(
        r"```(?:python3?|py|cpp|c\+\+|bash|sh|json|rust|go|js|ts)?\s*\n(.*?)```",
        text,
        flags=re.S | re.I,
    )
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def extract_unified_diff(text: str) -> str:
    """Extract a unified diff patch from fenced diff blocks or raw diff output."""
    if not text:
        return ""
    diff_blocks = re.findall(r"```(?:diff|patch)\s*\n(.*?)```", text, flags=re.S | re.I)
    if diff_blocks:
        return "\n".join(b.rstrip() for b in diff_blocks if b.strip()) + "\n"
    # Check any fenced block containing unified diff headers
    for b in re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.S):
        if ("--- " in b and "+++ " in b and "@@ " in b) or "diff --git " in b:
            return b.rstrip() + "\n"
    if ("--- " in text and "+++ " in text and "@@ " in text) or "diff --git " in text:
        lines = text.splitlines()
        start = next(
            (i for i, ln in enumerate(lines) if ln.startswith("diff --git ") or ln.startswith("--- ")),
            0,
        )
        return "\n".join(lines[start:]).rstrip() + "\n"
    return ""


def extract_file_blocks(text: str) -> Dict[str, str]:
    """Extract multi-file replacement blocks in common agent formats:
      1) === FILE: path/to/file.py ===
         ```python
         ...
         ```
      2) ### File: path/to/file.py  (or **File: `path/to/file.py`**)
         ```python
         ...
         ```
      3) ```python:path/to/file.py   (or ```file=path/to/file.py)
         ...
         ```
    """
    files: Dict[str, str] = {}
    if not text:
        return files

    # Pattern 1 & 2: explicit header immediately preceding a fenced code block
    header_pat = re.compile(
        r"(?:^|\n)(?:===\s*FILE:\s*([^\n=]+?)\s*===|#{1,4}\s*(?:File|FILE)\s*:\s*`?([^\n`]+?)`?|\*\*(?:File|FILE)\s*:\s*`?([^\n`*]+?)`?\*\*)\s*\n"
        r"```[^\n]*\n(.*?)```",
        flags=re.S,
    )
    for m in header_pat.finditer(text):
        rel = (m.group(1) or m.group(2) or m.group(3) or "").strip().strip("`\"'")
        if rel:
            files[rel] = m.group(4)

    if files:
        return files

    # Pattern 3: fenced info string with colon or file=
    fence_pat = re.compile(
        r"```(?:[a-zA-Z0-9_+-]+:(?P<p1>[^\s`]+)|file=(?P<p2>[^\s`]+))\s*\n(?P<body>.*?)```",
        flags=re.S,
    )
    for m in fence_pat.finditer(text):
        rel = (m.group("p1") or m.group("p2") or "").strip().strip("`\"'")
        if rel:
            files[rel] = m.group("body")

    return files


def extract_boxed_answer(text: str) -> Optional[str]:
    if not text:
        return None
    matches = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}", text)
    if matches:
        return matches[-1].strip().replace(",", "").replace("$", "")
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\*?\*?([^\n*]+)\*?\*?", text, flags=re.I)
    if m:
        return m[-1].strip().rstrip(".")
    return None


def query_candidate(
    base_url: str,
    api_key: Optional[str],
    prompt: str,
    *,
    model: str = "default",
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
    max_tokens: int = 16384,
    enable_thinking: bool = True,
    loop_depth: int = 1,
    loop_cd_omega: float = 0.0,
    reasoning_budget: int = -1,
    reasoning_budget_message: str = DEFAULT_BUDGET_MSG,
    timeout_s: int = 900,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "reasoning_budget": reasoning_budget,
    }
    if loop_depth > 1:
        body["loop_depth"] = loop_depth
        body["loop_cd_omega"] = loop_cd_omega
    if reasoning_budget >= 0 and reasoning_budget_message:
        body["reasoning_budget_message"] = reasoning_budget_message

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = f"{base_url.rstrip('/')}/chat/completions"
    t0 = time.monotonic()
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    tim = data.get("timings", {})
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": data["choices"][0].get("finish_reason"),
        "predicted_n": int(tim.get("predicted_n", 0)),
        "tok_s": round(float(tim.get("predicted_per_second", 0.0)), 2),
        "wall_s": round(wall_s, 3),
        "seed": seed,
        "loop_depth": loop_depth,
        "loop_cd_omega": loop_cd_omega,
    }


def _safe_rel_path(sandbox_root: Path, rel: str) -> Optional[Path]:
    clean = rel.strip().lstrip("/")
    if clean.startswith("a/") or clean.startswith("b/"):
        clean = clean[2:]
    if not clean or ".." in Path(clean).parts:
        return None
    target = (sandbox_root / clean).resolve()
    try:
        target.relative_to(sandbox_root.resolve())
    except ValueError:
        return None
    return target


def _is_git_repo(repo_dir: Path) -> bool:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0 and proc.stdout.strip() == "true"
    except Exception:
        return False


def _create_repo_sandbox(repo_dir: Path, sandbox_parent: Path) -> Tuple[Path, bool]:
    """Create an isolated sandbox of `repo_dir` without ever modifying `repo_dir`.

    Uses `git worktree add --detach` when `repo_dir` is a git repo (and mirrors any
    unstaged tracked changes into the worktree), falling back to `shutil.copytree`.
    Returns `(sandbox_path, is_git_worktree)`.
    """
    sandbox_path = sandbox_parent / "worktree"
    if _is_git_repo(repo_dir):
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "add", "--detach", "--quiet", str(sandbox_path), "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            # Mirror any uncommitted tracked modifications from repo_dir into the isolated worktree
            st = subprocess.run(
                ["git", "-C", str(repo_dir), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if st.returncode == 0:
                for line in st.stdout.splitlines():
                    if len(line) < 4:
                        continue
                    code = line[:2]
                    rel = line[3:].strip()
                    if " -> " in rel:
                        rel = rel.split(" -> ")[-1].strip()
                    src = repo_dir / rel
                    dst = sandbox_path / rel
                    if "D" in code:
                        if dst.exists():
                            dst.unlink()
                    elif src.is_file():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)
            return sandbox_path, True

    shutil.copytree(repo_dir, sandbox_path, symlinks=True)
    return sandbox_path, False


def _cleanup_repo_sandbox(repo_dir: Path, sandbox_path: Path, is_worktree: bool) -> None:
    if is_worktree:
        subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(sandbox_path)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "worktree", "prune"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    if sandbox_path.exists():
        shutil.rmtree(sandbox_path, ignore_errors=True)


def run_repo_verifier(
    content: str,
    repo_dir: Path,
    test_cmd: str,
    *,
    patch_mode: str = "auto",
    timeout_s: float = 30.0,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Apply candidate multi-file edits inside an isolated git worktree/snapshot sandbox,
    run `test_cmd`, capture the verified diff/files, and always clean up the sandbox cleanly.
    """
    file_blocks: Dict[str, str] = {}
    diff_text = ""

    if patch_mode in ("auto", "file-blocks"):
        file_blocks = extract_file_blocks(content)
    if patch_mode in ("auto", "unified-diff") and not file_blocks:
        diff_text = extract_unified_diff(content)

    if not file_blocks and not diff_text:
        return False, "no_applicable_patch_or_file_blocks_found", {"applied_mode": "none", "files": {}, "diff": ""}

    with tempfile.TemporaryDirectory(prefix="hermes_repo_sbx_") as td:
        sandbox_path, is_wt = _create_repo_sandbox(repo_dir, Path(td))
        try:
            applied_mode = ""
            applied_files: List[str] = []
            if file_blocks:
                applied_mode = "file-blocks"
                for rel, body in file_blocks.items():
                    dst = _safe_rel_path(sandbox_path, rel)
                    if dst is None:
                        return False, f"unsafe_relative_path:{rel}", {"applied_mode": applied_mode, "files": {}, "diff": ""}
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(body, encoding="utf-8")
                    applied_files.append(rel)
            else:
                applied_mode = "unified-diff"
                patch_file = Path(td) / "candidate.patch"
                patch_file.write_text(diff_text, encoding="utf-8")
                ap = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", str(patch_file)],
                    cwd=str(sandbox_path),
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if ap.returncode != 0:
                    ap2 = subprocess.run(
                        ["patch", "-p1", "--batch", "-i", str(patch_file)],
                        cwd=str(sandbox_path),
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if ap2.returncode != 0:
                        err = (ap.stderr or ap2.stderr or ap2.stdout or "patch_apply_failed").strip()
                        return False, f"PATCH_APPLY_FAILED:\n{err[:800]}", {
                            "applied_mode": applied_mode,
                            "files": {},
                            "diff": diff_text,
                        }

            # Capture exact unified diff inside sandbox
            captured_diff = diff_text
            if _is_git_repo(sandbox_path):
                subprocess.run(["git", "add", "-N", "."], cwd=str(sandbox_path), capture_output=True, timeout=10)
                df = subprocess.run(["git", "diff", "HEAD"], cwd=str(sandbox_path), capture_output=True, text=True, timeout=15)
                if df.returncode == 0 and df.stdout.strip():
                    captured_diff = df.stdout
                if not applied_files:
                    nf = subprocess.run(["git", "diff", "--name-only", "HEAD"], cwd=str(sandbox_path), capture_output=True, text=True, timeout=10)
                    if nf.returncode == 0:
                        applied_files = [ln.strip() for ln in nf.stdout.splitlines() if ln.strip()]

            # Snapshot modified file contents for reliable application back to repo_dir if passing
            verified_files: Dict[str, str] = {}
            for rel in applied_files:
                fp = _safe_rel_path(sandbox_path, rel)
                if fp and fp.is_file():
                    verified_files[rel] = fp.read_text(encoding="utf-8")

            try:
                proc = subprocess.run(
                    test_cmd,
                    shell=True,
                    cwd=str(sandbox_path),
                    text=True,
                    capture_output=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"timeout_{timeout_s}s", {
                    "applied_mode": applied_mode,
                    "files": verified_files,
                    "diff": captured_diff,
                }
            except Exception as exc:
                return False, f"exec_error:{exc}", {
                    "applied_mode": applied_mode,
                    "files": verified_files,
                    "diff": captured_diff,
                }

            meta = {
                "applied_mode": applied_mode,
                "modified_files": sorted(verified_files.keys()),
                "files": verified_files,
                "diff": captured_diff,
            }
            if proc.returncode == 0:
                return True, (proc.stdout.strip() or "ok")[:400], meta
            parts = []
            if proc.stdout.strip():
                parts.append(f"STDOUT:\n{proc.stdout.strip()[-800:]}")
            if proc.stderr.strip():
                parts.append(f"STDERR:\n{proc.stderr.strip()[-800:]}")
            detail = "\n".join(parts) or f"rc={proc.returncode}"
            return False, detail, meta
        finally:
            _cleanup_repo_sandbox(repo_dir, sandbox_path, is_wt)


def apply_verified_repo_patch(repo_dir: Path, meta: Dict[str, Any]) -> Tuple[bool, str]:
    """Apply a verified-passing multi-file edit back to `repo_dir`."""
    files = meta.get("files") or {}
    diff = meta.get("diff") or ""
    if files:
        for rel, body in files.items():
            dst = _safe_rel_path(repo_dir, rel)
            if dst is None:
                return False, f"unsafe_path:{rel}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(body, encoding="utf-8")
        return True, f"applied_{len(files)}_files"
    if diff.strip():
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as tf:
            tf.write(diff)
            pf = tf.name
        try:
            ap = subprocess.run(
                ["git", "-C", str(repo_dir), "apply", "--whitespace=nowarn", pf],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if ap.returncode == 0:
                return True, "applied_git_diff"
            return False, ap.stderr[:400]
        finally:
            try:
                os.unlink(pf)
            except OSError:
                pass
    return False, "empty_patch"


def run_code_verifier(
    code: str,
    test_cmd: str,
    solution_filename: str = "solution.py",
    timeout_s: float = 15.0,
) -> Tuple[bool, str]:
    """Run a user test command in an isolated temporary directory containing `solution_filename`."""
    if not code.strip():
        return False, "empty_code"
    with tempfile.TemporaryDirectory(prefix="hermes_tts_") as td:
        sol_path = Path(td) / solution_filename
        sol_path.write_text(code, encoding="utf-8")
        cmd_str = test_cmd.replace("{solution}", str(sol_path))
        try:
            proc = subprocess.run(
                shlex.split(cmd_str),
                cwd=td,
                text=True,
                capture_output=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout_{timeout_s}s"
        except Exception as exc:
            return False, f"exec_error:{exc}"
        if proc.returncode == 0:
            return True, (proc.stdout.strip() or "ok")[:400]
        parts = []
        if proc.stdout.strip():
            parts.append(f"STDOUT:\n{proc.stdout.strip()[-600:]}")
        if proc.stderr.strip():
            parts.append(f"STDERR:\n{proc.stderr.strip()[-600:]}")
        detail = "\n".join(parts) or f"rc={proc.returncode}"
        return False, detail


def build_repair_prompt(
    prompt: str,
    prev_output: str,
    failure_detail: str,
    *,
    repo_mode: bool = False,
    patch_mode: str = "auto",
) -> str:
    if repo_mode:
        fmt_hint = (
            "Output a complete corrected unified diff inside a ```diff``` block."
            if patch_mode == "unified-diff"
            else (
                "Output the complete corrected file contents for every modified file using exact headers:\n"
                "=== FILE: relative/path.py ===\n```python\n<full file content>\n```"
            )
        )
        return (
            f"{prompt}\n\n"
            "### Previous Multi-File Attempt (FAILED Verification)\n"
            f"{prev_output[:3000]}\n\n"
            "### Test Suite / Patch Failure Output\n"
            f"```\n{failure_detail[:1500]}\n```\n\n"
            "Diagnose the exact bug across the repository files revealed by the failure above. "
            f"{fmt_hint}"
        )
    return (
        f"{prompt}\n\n"
        "### Previous Attempt (FAILED Verification)\n"
        f"```python\n{prev_output if prev_output.strip() else '# (empty)'}\n```\n\n"
        "### Verifier Failure Output\n"
        f"```\n{failure_detail[:1200]}\n```\n\n"
        "Diagnose the exact logical, algorithmic, complexity, or edge-case bug revealed by the "
        "verifier failure above. Output a complete, corrected solution inside a single fenced code block."
    )


def generate_codet_asserts(
    base_url: str,
    api_key: Optional[str],
    prompt: str,
    sample_code: str,
    *,
    seed: int = 90001,
    codet_budget: int = 768,
) -> Tuple[List[str], float]:
    """Fast T=1 pass to synthesize 6-8 standalone Python edge-case assert statements."""
    gen_prompt = (
        f"Original Task:\n{prompt}\n\n"
        f"Reference Interface (from a candidate solution):\n```python\n{sample_code[:1600]}\n```\n\n"
        "Write 6 to 8 independent, concise Python `assert` statements testing tricky boundary and corner cases "
        "(empty/singleton inputs, duplicates, ties, negative/zero values, off-by-one boundaries) using the exact "
        "function or class name defined above.\n"
        "Output ONLY a ```python``` block with one `assert ...` statement per line (no imports needed unless inline, no explanations)."
    )
    t0 = time.monotonic()
    try:
        r = query_candidate(
            base_url,
            api_key,
            gen_prompt,
            temperature=0.2,
            seed=seed,
            max_tokens=1536,
            enable_thinking=True,
            loop_depth=1,
            loop_cd_omega=0.0,
            reasoning_budget=codet_budget,
            reasoning_budget_message="\nOutput the Python assert block now.\n",
            timeout_s=180,
        )
        block = extract_code_block(r["content"])
        asserts = [ln.strip() for ln in block.splitlines() if ln.strip().startswith("assert ")]
        return asserts[:10], round(time.monotonic() - t0, 3)
    except Exception:
        return [], round(time.monotonic() - t0, 3)


def run_codet_assert_vote(
    passing: List[Dict[str, Any]],
    asserts: List[str],
    timeout_s: float = 8.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Score passing candidates against self-generated edge-case asserts with median-length tie-break."""
    m = len(passing)
    if m <= 1:
        return passing[0], {"n_asserts": 0, "scores": [0.0]}
    if not asserts:
        ordered = sorted(passing, key=lambda e: e["predicted_n"])
        return ordered[len(ordered) // 2], {"n_asserts": 0, "fallback": "median_pred"}

    matrix: List[List[bool]] = [[False] * len(asserts) for _ in range(m)]
    with tempfile.TemporaryDirectory(prefix="hermes_codet_") as td:
        asserts_path = Path(td) / "asserts.json"
        asserts_path.write_text(json.dumps(asserts), encoding="utf-8")
        for ci, cand in enumerate(passing):
            rpath = Path(td) / f"cand_{ci}.py"
            harness = (
                cand["code"]
                + f"""

import json as _json
_asserts = _json.loads(open({str(asserts_path)!r}).read())
_res = []
for _stmt in _asserts:
    try:
        exec(_stmt, globals())
        _res.append(True)
    except Exception:
        _res.append(False)
print("__CODET__" + _json.dumps(_res))
"""
            )
            rpath.write_text(harness, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(rpath)],
                    cwd=td,
                    text=True,
                    capture_output=True,
                    timeout=timeout_s,
                )
                if "__CODET__" in proc.stdout:
                    arr = json.loads(proc.stdout.split("__CODET__")[-1].strip().splitlines()[0])
                    for ti in range(min(len(arr), len(asserts))):
                        matrix[ci][ti] = bool(arr[ti])
            except Exception:
                pass

    scores = [0.0] * m
    active_asserts = 0
    for ti in range(len(asserts)):
        passers = [ci for ci in range(m) if matrix[ci][ti]]
        if not passers:
            continue
        active_asserts += 1
        w = 1.0 + (float(len(passers)) / float(m))
        for ci in passers:
            scores[ci] += w

    max_s = max(scores)
    tied = [passing[i] for i in range(m) if abs(scores[i] - max_s) < 1e-6]
    tied_sorted = sorted(tied, key=lambda e: e["predicted_n"])
    winner = tied_sorted[len(tied_sorted) // 2]
    return winner, {
        "n_asserts": len(asserts),
        "active_asserts": active_asserts,
        "scores": [round(s, 3) for s in scores],
        "winner_idx": winner["idx"],
    }


def _pick_median(cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    ordered = sorted(cands, key=lambda e: e["predicted_n"])
    return ordered[len(ordered) // 2]


def _evaluate_candidate(
    idx: int,
    stage: str,
    resp: Dict[str, Any],
    *,
    test_cmd: Optional[str],
    solution_filename: str,
    test_timeout_s: float,
    repo_dir: Optional[Path] = None,
    patch_mode: str = "auto",
) -> Dict[str, Any]:
    if repo_dir is not None:
        if test_cmd:
            ok, detail, rmeta = run_repo_verifier(
                resp["content"], repo_dir, test_cmd, patch_mode=patch_mode, timeout_s=test_timeout_s
            )
        else:
            ok, detail, rmeta = bool(resp["content"].strip()), "no_verifier", {"applied_mode": "none", "files": {}, "diff": ""}
        code_payload = rmeta.get("diff") or resp["content"]
        return {
            "idx": idx,
            "stage": stage,
            "passed": ok,
            "detail": detail,
            "code": code_payload,
            "repo_meta": rmeta,
            "predicted_n": resp["predicted_n"],
            "tok_s": resp["tok_s"],
            "wall_s": resp["wall_s"],
            "finish_reason": resp["finish_reason"],
            "content": resp["content"],
        }

    code = extract_code_block(resp["content"])
    if test_cmd:
        ok, detail = run_code_verifier(code, test_cmd, solution_filename, test_timeout_s)
    else:
        ok, detail = bool(code.strip()), "no_verifier"
    return {
        "idx": idx,
        "stage": stage,
        "passed": ok,
        "detail": detail,
        "code": code,
        "repo_meta": None,
        "predicted_n": resp["predicted_n"],
        "tok_s": resp["tok_s"],
        "wall_s": resp["wall_s"],
        "finish_reason": resp["finish_reason"],
        "content": resp["content"],
    }


def _strip_heavy(cand: Dict[str, Any]) -> Dict[str, Any]:
    out = {k_: v_ for k_, v_ in cand.items() if k_ not in ("content", "code", "repo_meta")}
    if cand.get("repo_meta"):
        out["applied_mode"] = cand["repo_meta"].get("applied_mode")
        out["modified_files"] = cand["repo_meta"].get("modified_files", [])
    return out


def solve_code_tts(
    prompt: str,
    *,
    k: int = 2,
    test_cmd: Optional[str] = None,
    solution_filename: str = "solution.py",
    repo_dir: Optional[Path] = None,
    patch_mode: str = "auto",
    apply_patch: bool = True,
    out_patch: str = "",
    escalate: bool = False,
    escalate_mix: str = "hybrid",
    escalate_t3: bool = False,
    repair: bool = False,
    codet: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    loop_depth: int = 1,
    loop_cd_omega: float = 0.0,
    reasoning_budget: int = 12288,
    repair_budget: int = 8192,
    codet_budget: int = 768,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    seed_base: int = 1000,
    test_timeout_s: float = 30.0,
) -> Dict[str, Any]:
    """Adaptive & Parallel Best-of-K coding solver with repo-dir sandbox, stderr repair, T=3 escalation & CodeT."""
    t_start = time.monotonic()
    stages: List[Dict[str, Any]] = []
    evaluated: List[Dict[str, Any]] = []
    repair_triggered = False
    t3_triggered = False
    repo_mode = repo_dir is not None

    if escalate:
        # Stage 0: Single fast T=1 pass (returns immediately in 1.0x wall time on PASS!)
        r_fast = query_candidate(
            base_url,
            api_key,
            prompt,
            temperature=temperature,
            seed=seed_base,
            max_tokens=max_tokens,
            loop_depth=1,
            loop_cd_omega=0.0,
            reasoning_budget=reasoning_budget,
        )
        c0 = _evaluate_candidate(
            0, "stage0_t1_fast", r_fast,
            test_cmd=test_cmd, solution_filename=solution_filename,
            test_timeout_s=test_timeout_s, repo_dir=repo_dir, patch_mode=patch_mode,
        )
        evaluated.append(c0)
        stages.append({"stage": "stage0_t1_fast", "candidates": [_strip_heavy(c0)]})

        if not c0["passed"] and test_cmd:
            # Stage 1 (only on Stage 0 FAIL): K parallel T=1 candidates (Kx repair OR 1x fresh + (K-1)x repair)
            repair_triggered = True
            rep_prompt = build_repair_prompt(
                prompt,
                c0["content"] if repo_mode else c0["code"],
                c0["detail"],
                repo_mode=repo_mode,
                patch_mode=patch_mode,
            )
            s1_seeds = [seed_base + 100000 + 10000 * (i + 1) for i in range(k)]
            s1_jobs: List[Tuple[str, str, int, int, int]] = []
            for i, s in enumerate(s1_seeds):
                if escalate_mix == "hybrid" and i == 0:
                    s1_jobs.append(("fresh", prompt, s, reasoning_budget, max_tokens))
                else:
                    s1_jobs.append((
                        "repair",
                        rep_prompt,
                        s,
                        repair_budget,
                        min(max_tokens, max(repair_budget + 4096, 8192)),
                    ))

            with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
                futs = [
                    ex.submit(
                        query_candidate,
                        base_url,
                        api_key,
                        j_prompt,
                        temperature=temperature,
                        seed=j_seed,
                        max_tokens=j_max_tok,
                        loop_depth=loop_depth,
                        loop_cd_omega=loop_cd_omega,
                        reasoning_budget=j_budget,
                    )
                    for _, j_prompt, j_seed, j_budget, j_max_tok in s1_jobs
                ]
                s1_resps = [f.result() for f in futs]

            s1_eval: List[Dict[str, Any]] = []
            for j, ((j_kind, _, _, _, _), r) in enumerate(zip(s1_jobs, s1_resps)):
                cj = _evaluate_candidate(
                    len(evaluated) + j, f"stage1_{j_kind}_t{loop_depth}", r,
                    test_cmd=test_cmd, solution_filename=solution_filename,
                    test_timeout_s=test_timeout_s, repo_dir=repo_dir, patch_mode=patch_mode,
                )
                s1_eval.append(cj)
            evaluated.extend(s1_eval)
            stages.append({
                "stage": f"stage1_adaptive_{escalate_mix}_k{k}",
                "candidates": [_strip_heavy(e) for e in s1_eval],
            })
    else:
        # Non-adaptive mode: Stage 1 Parallel Best-of-K
        seeds = [seed_base + 10000 * (i + 1) for i in range(k)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
            futs = [
                ex.submit(
                    query_candidate,
                    base_url,
                    api_key,
                    prompt,
                    temperature=temperature,
                    seed=s,
                    max_tokens=max_tokens,
                    loop_depth=loop_depth,
                    loop_cd_omega=loop_cd_omega,
                    reasoning_budget=reasoning_budget,
                )
                for s in seeds
            ]
            resps = [f.result() for f in futs]

        for idx, r in enumerate(resps):
            evaluated.append(
                _evaluate_candidate(
                    idx, f"bo{k}_t{loop_depth}", r,
                    test_cmd=test_cmd, solution_filename=solution_filename,
                    test_timeout_s=test_timeout_s, repo_dir=repo_dir, patch_mode=patch_mode,
                )
            )
        stages.append({
            "stage": f"bo{k}_t{loop_depth}",
            "candidates": [_strip_heavy(e) for e in evaluated],
        })

        passing_s1 = [e for e in evaluated if e["passed"]]
        repair_triggered = bool(repair and test_cmd and not passing_s1)
        if repair_triggered:
            seed_cand = next((e for e in evaluated if e["code"].strip()), evaluated[0])
            rep_prompt = build_repair_prompt(
                prompt,
                seed_cand["content"] if repo_mode else seed_cand["code"],
                seed_cand["detail"],
                repo_mode=repo_mode,
                patch_mode=patch_mode,
            )
            rep_seeds = [seed_base + 100000 + 10000 * (i + 1) for i in range(k)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
                futs = [
                    ex.submit(
                        query_candidate,
                        base_url,
                        api_key,
                        rep_prompt,
                        temperature=temperature,
                        seed=s,
                        max_tokens=min(max_tokens, max(repair_budget + 4096, 8192)),
                        loop_depth=loop_depth,
                        loop_cd_omega=loop_cd_omega,
                        reasoning_budget=repair_budget,
                    )
                    for s in rep_seeds
                ]
                rep_resps = [f.result() for f in futs]

            rep_eval: List[Dict[str, Any]] = []
            for j, r in enumerate(rep_resps):
                rep_eval.append(
                    _evaluate_candidate(
                        len(evaluated) + j, f"repair_bo{k}_t{loop_depth}", r,
                        test_cmd=test_cmd, solution_filename=solution_filename,
                        test_timeout_s=test_timeout_s, repo_dir=repo_dir, patch_mode=patch_mode,
                    )
                )
            evaluated.extend(rep_eval)
            stages.append({
                "stage": f"repair_bo{k}_t{loop_depth}",
                "candidates": [_strip_heavy(e) for e in rep_eval],
            })

    passing = [e for e in evaluated if e["passed"]]

    # Optional Stage 2 (--escalate-t3): Structured v2.2 T=3+CD bug-fix pass on persistent failure
    if escalate_t3 and test_cmd and not passing:
        t3_triggered = True
        seed_cand = next((e for e in reversed(evaluated) if e["code"].strip()), evaluated[0])
        t3_prompt = build_repair_prompt(
            prompt,
            seed_cand["content"] if repo_mode else seed_cand["code"],
            seed_cand["detail"],
            repo_mode=repo_mode,
            patch_mode=patch_mode,
        )
        r_t3 = query_candidate(
            base_url,
            api_key,
            t3_prompt,
            temperature=temperature,
            seed=seed_base + 200001,
            max_tokens=min(max_tokens, max(repair_budget + 4096, 8192)),
            loop_depth=3,
            loop_cd_omega=0.20,
            reasoning_budget=repair_budget,
        )
        c_t3 = _evaluate_candidate(
            len(evaluated), "stage2_escalate_v22_t3", r_t3,
            test_cmd=test_cmd, solution_filename=solution_filename,
            test_timeout_s=test_timeout_s, repo_dir=repo_dir, patch_mode=patch_mode,
        )
        evaluated.append(c_t3)
        stages.append({"stage": "stage2_escalate_v22_t3", "candidates": [_strip_heavy(c_t3)]})
        passing = [e for e in evaluated if e["passed"]]

    # Stage 3: CodeT self-generated edge-case assert cross-voting (single-file Python when >=2 pass)
    codet_triggered = False
    codet_diag: Dict[str, Any] = {}
    if not repo_mode and len(passing) >= 2 and codet and solution_filename.endswith(".py"):
        codet_triggered = True
        asserts, codet_wall = generate_codet_asserts(
            base_url, api_key, prompt, passing[0]["code"], seed=seed_base + 250000, codet_budget=codet_budget
        )
        chosen, codet_diag = run_codet_assert_vote(passing, asserts)
        codet_diag["gen_wall_s"] = codet_wall
        stages.append({"stage": "codet_cross_vote", **codet_diag})
    elif passing:
        chosen = _pick_median(passing)
    else:
        chosen = evaluated[0]

    # Repo-mode patch export & verified application (NEVER dirties repo_dir on failure!)
    patch_applied = False
    patch_apply_detail = "not_applicable"
    if repo_mode:
        if passing and chosen.get("repo_meta"):
            diff_str = chosen["repo_meta"].get("diff") or ""
            if out_patch and diff_str:
                Path(out_patch).write_text(diff_str, encoding="utf-8")
            if apply_patch:
                patch_applied, patch_apply_detail = apply_verified_repo_patch(repo_dir, chosen["repo_meta"])
            else:
                patch_apply_detail = "dry_run_not_applied"
        else:
            patch_apply_detail = "rollback_clean_no_passing_candidate"

    return {
        "mode": "code-repair" if (repair or escalate) else ("code-codet" if codet else "code"),
        "repo_mode": repo_mode,
        "escalate": escalate,
        "escalate_mix": escalate_mix if escalate else None,
        "escalate_t3_triggered": t3_triggered,
        "repair_triggered": repair_triggered,
        "codet_triggered": codet_triggered,
        "codet_diag": codet_diag,
        "verified_pass": bool(passing),
        "patch_applied": patch_applied,
        "patch_apply_detail": patch_apply_detail,
        "modified_files": (chosen.get("repo_meta") or {}).get("modified_files", []) if repo_mode else [],
        "chosen_stage": chosen["stage"],
        "chosen_idx": chosen["idx"],
        "code": chosen["code"],
        "content": chosen["content"],
        "total_wall_s": round(time.monotonic() - t_start, 3),
        "stages": stages,
    }


def solve_math_tts(
    prompt: str,
    *,
    k: int = 4,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    loop_depth: int = 1,
    loop_cd_omega: float = 0.0,
    reasoning_budget: int = 12288,
    max_tokens: int = 16384,
    temperature: float = 0.6,
    seed_base: int = 1000,
) -> Dict[str, Any]:
    """Parallel Best-of-K math solver using self-consistency majority voting on \\boxed{} answers."""
    t_start = time.monotonic()
    seeds = [seed_base + 10000 * (i + 1) for i in range(k)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        futs = [
            ex.submit(
                query_candidate,
                base_url,
                api_key,
                prompt,
                temperature=temperature,
                seed=s,
                max_tokens=max_tokens,
                loop_depth=loop_depth,
                loop_cd_omega=loop_cd_omega,
                reasoning_budget=reasoning_budget,
            )
            for s in seeds
        ]
        resps = [f.result() for f in futs]

    answers: List[Optional[str]] = []
    for r in resps:
        ans = extract_boxed_answer(r["content"]) or extract_boxed_answer(r["reasoning"])
        answers.append(ans)

    votes = collections.Counter(a for a in answers if a is not None)
    if votes:
        max_count = max(votes.values())
        tied = [a for a, cnt in votes.items() if cnt == max_count]
        def median_len(ans_val: str) -> int:
            lens = sorted(r["predicted_n"] for r, a in zip(resps, answers) if a == ans_val)
            return lens[len(lens) // 2]
        winner_ans = min(tied, key=median_len)
        matching_idxs = sorted((i for i, a in enumerate(answers) if a == winner_ans), key=lambda i: resps[i]["predicted_n"])
        chosen_idx = matching_idxs[len(matching_idxs) // 2]
    else:
        winner_ans = None
        chosen_idx = 0

    return {
        "mode": "math",
        "k": k,
        "answer": winner_ans,
        "votes": dict(votes),
        "chosen_idx": chosen_idx,
        "content": resps[chosen_idx]["content"],
        "total_wall_s": round(time.monotonic() - t_start, 3),
        "candidates": [
            {
                "idx": i,
                "answer": answers[i],
                "predicted_n": r["predicted_n"],
                "tok_s": r["tok_s"],
                "wall_s": r["wall_s"],
                "finish_reason": r["finish_reason"],
            }
            for i, r in enumerate(resps)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hermes Adaptive TTS, Multi-File Repo Sandbox, Stderr-Repair & CodeT Solver")
    ap.add_argument("mode", choices=["code", "code-repair", "code-codet", "math"])
    ap.add_argument("--prompt", default="")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--loop-depth", type=int, default=1)
    ap.add_argument("--loop-cd-omega", type=float, default=0.0)
    ap.add_argument("--reasoning-budget", type=int, default=12288)
    ap.add_argument("--repair-budget", type=int, default=8192)
    ap.add_argument("--codet-budget", type=int, default=768)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--test-cmd", default="", help="(code modes) verifier command; {solution} expands to solution path in single-file mode")
    ap.add_argument("--test-timeout", type=float, default=30.0)
    ap.add_argument("--solution-filename", default="solution.py")
    ap.add_argument("--repo-dir", default="", help="Enable workspace-aware multi-file git worktree/snapshot verification against this directory")
    ap.add_argument("--patch-mode", choices=["auto", "file-blocks", "unified-diff"], default="auto")
    ap.add_argument("--out-patch", default="", help="(repo mode) write verified unified diff to this path")
    ap.add_argument("--no-apply", action="store_true", help="(repo mode) verify in isolated sandbox without applying to --repo-dir")
    ap.add_argument("--escalate", action="store_true", help="Adaptive 1x Fast T=1 -> Kx Parallel Repair on Stage-0 failure")
    ap.add_argument("--escalate-mix", choices=["repair", "hybrid"], default="hybrid", help="Stage-1 mix under --escalate: 1x fresh + (K-1)x repair (hybrid, default) or Kx repair")
    ap.add_argument("--escalate-t3", action="store_true", help="Run Stage-2 v2.2 T=3+CD (omega=0.20) repair pass if Stage 1 fails")
    ap.add_argument("--repair", action="store_true", help="Enable Stage-2 stderr-guided parallel BoK repair on 0-pass")
    ap.add_argument("--codet", action="store_true", help="Enable CodeT self-generated edge-case assert cross-voting when >=2 pass")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt.strip():
        ap.error("Provide --prompt or --prompt-file")

    api_key = resolve_api_key(args.api_key or None)
    if args.mode in ("code", "code-repair", "code-codet"):
        use_repair = args.repair or (args.mode == "code-repair")
        use_codet = args.codet or (args.mode == "code-codet")
        repo_path = Path(args.repo_dir).resolve() if args.repo_dir else None
        res = solve_code_tts(
            prompt,
            k=args.k,
            test_cmd=args.test_cmd or None,
            solution_filename=args.solution_filename,
            repo_dir=repo_path,
            patch_mode=args.patch_mode,
            apply_patch=not args.no_apply,
            out_patch=args.out_patch,
            escalate=args.escalate,
            escalate_mix=args.escalate_mix,
            escalate_t3=args.escalate_t3,
            repair=use_repair,
            codet=use_codet,
            base_url=args.base_url,
            api_key=api_key,
            loop_depth=args.loop_depth,
            loop_cd_omega=args.loop_cd_omega,
            reasoning_budget=args.reasoning_budget,
            repair_budget=args.repair_budget,
            codet_budget=args.codet_budget,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed_base=args.seed,
            test_timeout_s=args.test_timeout,
        )
    else:
        res = solve_math_tts(
            prompt,
            k=args.k,
            base_url=args.base_url,
            api_key=api_key,
            loop_depth=args.loop_depth,
            loop_cd_omega=args.loop_cd_omega,
            reasoning_budget=args.reasoning_budget,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed_base=args.seed,
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k_: v_ for k_, v_ in res.items() if k_ != "content"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
