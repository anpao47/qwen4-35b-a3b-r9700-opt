#!/usr/bin/env python3
"""Phase 17B-3: Structured Agentic Planning & Bug-Repair Benchmark (T=1 vs Looped-Qwen4 v2.2 T=3).

Evaluates 40 structured tasks under identical fair reasoning_budget forcing:
  - 20 real HumanEvalFix Python bug-repair tasks (unit-test verified in subprocess sandbox)
  - 20 deterministic multi-step Agentic State-Machine & Resource-Planning tasks (exact verifier)

Measures per-arm accuracy, mean & median thinking tokens, total predicted tokens,
wall-clock latency, KV-cache growth, and paired Wilcoxon/sign-test compression vs T=1.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))

import amdgpu_guard as guard
import qwen4_eval as q4e

_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path.home() / "Models")))
DEFAULT_V22_T3 = str(_MODELS_DIR / "qwen4-35b-a3b/looped-qwen4-35b-a3b-v22/loop_qwen4_35b_v22_t3.gguf")


def generate_agentic_planner_tasks(n: int = 20, seed: int = 20261207) -> List[Dict[str, Any]]:
    """Generate deterministic multi-step stateful agentic constraint-planning problems."""
    rng = random.Random(seed)
    tasks: List[Dict[str, Any]] = []
    for idx in range(n):
        # State variables: budget, cpu_quota, mem_quota, locks (set), version, flags, log
        init_budget = rng.randint(80, 160)
        init_cpu = rng.randint(8, 16)
        init_mem = rng.randint(16, 32)
        n_steps = rng.randint(6, 9)

        # Build step specs and simulate exact ground truth
        budget = init_budget
        cpu = init_cpu
        mem = init_mem
        locks: List[str] = []
        version = 1
        status_log: List[str] = []
        rolled_back = 0

        step_descs: List[str] = []
        lock_names = ["db", "cache", "auth", "billing", "index"]

        for s in range(1, n_steps + 1):
            kind = rng.choice(["alloc_job", "acquire_lock", "release_lock", "upgrade_tx", "refund_audit"])
            if kind == "alloc_job":
                jname = f"J{s}"
                cost = rng.randint(15, 45)
                c_req = rng.randint(2, 6)
                m_req = rng.randint(4, 12)
                req_lock = rng.choice(lock_names[:3]) if rng.random() < 0.45 else None
                cond_txt = f"budget >= {cost}, cpu >= {c_req}, mem >= {m_req}"
                if req_lock:
                    cond_txt += f", AND lock '{req_lock}' is currently held"
                step_descs.append(
                    f"Step {s} (ALLOC {jname}): If {cond_txt}, subtract {cost} from budget, {c_req} from cpu, "
                    f"{m_req} from mem, and append '{jname}:ok' to log. Otherwise do NOT modify resources and append '{jname}:skip' to log."
                )
                ok = (budget >= cost and cpu >= c_req and mem >= m_req and (req_lock is None or req_lock in locks))
                if ok:
                    budget -= cost
                    cpu -= c_req
                    mem -= m_req
                    status_log.append(f"{jname}:ok")
                else:
                    status_log.append(f"{jname}:skip")

            elif kind == "acquire_lock":
                lk = rng.choice(lock_names[:4])
                fee = rng.randint(5, 15)
                step_descs.append(
                    f"Step {s} (LOCK {lk}): If '{lk}' is NOT in locks AND budget >= {fee}, add '{lk}' to locks, "
                    f"subtract {fee} from budget, and append 'lock:{lk}' to log. "
                    f"Otherwise append 'lock_noop:{lk}' to log."
                )
                if lk not in locks and budget >= fee:
                    locks.append(lk)
                    budget -= fee
                    status_log.append(f"lock:{lk}")
                else:
                    status_log.append(f"lock_noop:{lk}")

            elif kind == "release_lock":
                lk = rng.choice(lock_names[:4])
                reclaim_cpu = rng.randint(1, 3)
                step_descs.append(
                    f"Step {s} (UNLOCK {lk}): If '{lk}' IS currently in locks, remove '{lk}' from locks, "
                    f"add {reclaim_cpu} to cpu, and append 'unlock:{lk}' to log. "
                    f"Otherwise append 'unlock_miss:{lk}' to log."
                )
                if lk in locks:
                    locks.remove(lk)
                    cpu += reclaim_cpu
                    status_log.append(f"unlock:{lk}")
                else:
                    status_log.append(f"unlock_miss:{lk}")

            elif kind == "upgrade_tx":
                cost = rng.randint(20, 50)
                min_mem = rng.randint(8, 20)
                penalty = rng.randint(4, 12)
                step_descs.append(
                    f"Step {s} (TX_UPGRADE): Tentatively increment version by 1 and subtract {cost} from budget. "
                    f"Then validate invariant: (tentative budget >= 10 AND mem >= {min_mem}). "
                    f"If VALID, commit and append 'tx_ok:v' + str(version) to log. "
                    f"If INVALID, ROLLBACK version and budget to their values before Step {s}, THEN apply rollback fee: "
                    f"subtract {penalty} from budget (floored at 0), increment rolled_back by 1, and append 'tx_rb' to log."
                )
                t_ver = version + 1
                t_bud = budget - cost
                if t_bud >= 10 and mem >= min_mem:
                    version = t_ver
                    budget = t_bud
                    status_log.append(f"tx_ok:v{version}")
                else:
                    budget = max(0, budget - penalty)
                    rolled_back += 1
                    status_log.append("tx_rb")

            else:  # refund_audit
                bonus = rng.randint(12, 30)
                m_add = rng.randint(2, 6)
                thresh = rng.randint(40, 90)
                step_descs.append(
                    f"Step {s} (AUDIT): If budget < {thresh} OR rolled_back > 0, add {bonus} to budget and {m_add} to mem, "
                    f"and append 'audit:topup' to log. Otherwise subtract 5 from budget (floored at 0) and append 'audit:tax' to log."
                )
                if budget < thresh or rolled_back > 0:
                    budget += bonus
                    mem += m_add
                    status_log.append("audit:topup")
                else:
                    budget = max(0, budget - 5)
                    status_log.append("audit:tax")

        expected = {
            "budget": budget,
            "cpu": cpu,
            "mem": mem,
            "version": version,
            "rolled_back": rolled_back,
            "locks": sorted(locks),
            "log": status_log,
        }
        prompt = (
            f"You are executing an exact transactional state-machine plan (Scenario #{idx + 1}).\n"
            f"Initial state:\n"
            f"- budget = {init_budget}\n"
            f"- cpu = {init_cpu}\n"
            f"- mem = {init_mem}\n"
            f"- version = 1\n"
            f"- rolled_back = 0\n"
            f"- locks = [] (sorted list of held lock names)\n"
            f"- log = []\n\n"
            f"Execute Steps 1..{n_steps} strictly in order:\n"
            + "\n".join(step_descs)
            + "\n\nAfter completing all steps, return ONLY a single ```json``` block containing the exact final state object "
            "with keys: `budget` (int), `cpu` (int), `mem` (int), `version` (int), `rolled_back` (int), "
            "`locks` (alphabetically sorted list of strings), and `log` (list of strings)."
        )
        tasks.append({
            "suite": "agentic_planner",
            "id": f"agentic_plan_{idx:02d}",
            "prompt": prompt,
            "expected": expected,
            "seed": 31000 + idx,
        })
    return tasks


def load_humanevalfix_tasks(dataset_path: Path) -> List[Dict[str, Any]]:
    rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    tasks: List[Dict[str, Any]] = []
    for idx, r in enumerate(rows):
        buggy_code = r["declaration"] + r["buggy_solution"]
        prompt = (
            f"Fix the bug in the following Python function `{r['entry_point']}`.\n"
            f"Docstring specification:\n```text\n{r['docstring']}\n```\n\n"
            f"Buggy implementation:\n```python\n{buggy_code}\n```\n\n"
            f"Identify the exact bug and output the complete fixed function `{r['entry_point']}` "
            f"(including any needed imports from the declaration) inside a single ```python``` code block."
        )
        tasks.append({
            "suite": "humanevalfix",
            "id": r["task_id"].replace("/", "_"),
            "bug_type": r["bug_type"],
            "prompt": prompt,
            "declaration": r["declaration"],
            "import_code": r.get("import", ""),
            "test_setup": r.get("test_setup", ""),
            "test_code": r["test"],
            "entry_point": r["entry_point"],
            "seed": 41000 + idx,
        })
    return tasks


def extract_code_block(text: str, lang: str) -> str:
    pat = rf"```{lang}\s*\n(.*?)```"
    m = re.findall(pat, text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    if m2:
        return m2[-1].strip()
    return text.strip()


def verify_agentic_reply(content: str, expected: Dict[str, Any]) -> bool:
    raw = extract_code_block(content, "json")
    try:
        obj = json.loads(raw)
    except Exception:
        # Fallback: locate last {...} block
        m = re.findall(r"\{.*\}", content, flags=re.DOTALL)
        if not m:
            return False
        try:
            obj = json.loads(m[-1])
        except Exception:
            return False
    if not isinstance(obj, dict):
        return False
    try:
        return (
            int(obj.get("budget")) == expected["budget"]
            and int(obj.get("cpu")) == expected["cpu"]
            and int(obj.get("mem")) == expected["mem"]
            and int(obj.get("version")) == expected["version"]
            and int(obj.get("rolled_back")) == expected["rolled_back"]
            and sorted(obj.get("locks", [])) == expected["locks"]
            and list(obj.get("log", [])) == expected["log"]
        )
    except Exception:
        return False


def verify_humanevalfix_reply(content: str, task: Dict[str, Any]) -> bool:
    code = extract_code_block(content, "python")
    if f"def {task['entry_point']}" not in code:
        code = task["declaration"] + "\n" + code
    full_script = "\n".join([
        task.get("import_code", ""),
        task.get("test_setup", ""),
        code,
        task["test_code"],
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(full_script)
        tf_path = tf.name
    try:
        r = subprocess.run([sys.executable, tf_path], capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


def query_task(
    port: int,
    task: Dict[str, Any],
    *,
    loop_depth: int,
    loop_cd_omega: float,
    reasoning_budget: int,
    max_tokens: int,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "messages": [{"role": "user", "content": task["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "seed": task["seed"],
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_budget": reasoning_budget,
        "reasoning_budget_message": "\nI need to wrap up my reasoning now and output the final complete solution.\n",
    }
    if loop_depth > 1:
        body["loop_depth"] = loop_depth
        body["loop_cd_omega"] = loop_cd_omega
    else:
        body["loop_depth"] = 1
        body["loop_cd_omega"] = 0.0

    t0 = time.monotonic()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tim = d.get("timings", {})
    prompt_n = int(tim.get("prompt_n", 0))
    pred_n = int(tim.get("predicted_n", 0))
    # Estimate exact thinking tokens from character fraction when server doesn't separate them
    tot_chars = max(len(reasoning) + len(content), 1)
    think_tokens_est = int(round(pred_n * (len(reasoning) / tot_chars)))
    if task["suite"] == "agentic_planner":
        passed = verify_agentic_reply(content, task["expected"])
    else:
        passed = verify_humanevalfix_reply(content, task)
    return {
        "id": task["id"],
        "suite": task["suite"],
        "passed": passed,
        "finish_reason": d["choices"][0].get("finish_reason"),
        "wall_s": round(wall_s, 3),
        "prompt_n": prompt_n,
        "predicted_n": pred_n,
        "think_tokens_est": think_tokens_est,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "kv_total_tokens": prompt_n + pred_n,
        "tok_s": round(float(tim.get("predicted_per_second", 0.0)), 2),
    }


def binom_two_sided_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    m = min(k, n - k)
    p_tail = sum(math.comb(n, i) for i in range(m + 1)) / (2 ** n)
    return min(1.0, 2.0 * p_tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", required=True)
    ap.add_argument("--ld-library-path", required=True)
    ap.add_argument("--model", default=q4e.DEFAULT_MODEL)
    ap.add_argument("--engram", default=q4e.DEFAULT_ENGRAM)
    ap.add_argument("--v22-t3-adapter", default=DEFAULT_V22_T3)
    ap.add_argument("--humanevalfix-json", default="runs/phase17_opt17/17b3/datasets/humanevalfix_20.json")
    ap.add_argument("--arms", default="t1,v22_t3_w000,v22_t3_w020")
    ap.add_argument("--spec-draft-n-max", type=int, default=4)
    ap.add_argument("--reasoning-budget", type=int, default=12288)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--port", type=int, default=18170)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    agentic_tasks = generate_agentic_planner_tasks(20)
    hef_tasks = load_humanevalfix_tasks(Path(args.humanevalfix_json))
    all_tasks = agentic_tasks + hef_tasks
    print(f"Loaded 17B-3 suite: {len(agentic_tasks)} agentic_planner + {len(hef_tasks)} humanevalfix = {len(all_tasks)} tasks", flush=True)

    arm_defs = {
        "t1": (None, 1, 0.0),
        "v22_t3_w000": (args.v22_t3_adapter, 3, 0.0),
        "v22_t3_w020": (args.v22_t3_adapter, 3, 0.20),
    }
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    device_dir = guard.find_drm_device()
    sensors = guard.discover_hwmon(device_dir)
    idle_before = guard.sample_gpu(device_dir, sensors)
    assert idle_before["vram_used"] / (1024 * 1024) <= 512.0, "R9700 not idle!"

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = args.ld_library_path
    env.setdefault("GGML_VK_MMVQ_W32_MIN_N", "2")
    dvm3 = Path.home() / "Projects/DISIRI_MODEL_OPTIMIZATION/profiles/draft_vocab_qwen4_dvm3_32k_64k_128k.bin"
    if dvm3.exists():
        env.setdefault("LLAMA_MTP_DRAFT_VOCAB_MAP", str(dvm3))

    records: Dict[str, List[Dict[str, Any]]] = {}
    for arm in arms:
        adp, depth, omega = arm_defs[arm]
        cmd = [
            args.server_bin,
            "-m", args.model,
            "--ple", args.engram,
            "--device", "Vulkan1", "--split-mode", "none", "-ngl", "999", "--fit", "off",
            "-ot", "per_layer_token_embd=CPU",
            "--load-mode", "none", "--lazy-mode", "off",
            "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--parallel", str(args.concurrency), "--no-kv-unified",
            "--ctx-size", str(args.concurrency * 65536),
            "--batch-size", "1024", "--ubatch-size", "1024",
            "--ctx-checkpoints", "2", "--no-context-shift", "--cache-reuse", "0", "--cache-ram", "0",
            "--slot-prompt-similarity", "0.50",
            "--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.spec_draft_n_max),
            "--spec-mtp-lookup-min", "12", "--spec-mtp-lookup-max", "14",
            "--backend-sampling",
            "--jinja", "--reasoning-budget", "-1", "--reasoning-format", "deepseek", "--metrics",
            "--host", "127.0.0.1", "--port", str(args.port),
        ]
        if adp:
            cmd.extend(["--loop-adapter", adp, "--loop-depth", str(depth), "--loop-cd-omega", f"{omega:.2f}"])

        print(f"\n>>> Launching 17B-3 arm={arm} (T={depth}, omega={omega}, D={args.spec_draft_n_max})", flush=True)
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        arm_recs: List[Dict[str, Any]] = []
        t_arm = time.monotonic()
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError(f"llama-server exited early ({arm})")
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=1).status == 200:
                        break
                except Exception:
                    time.sleep(0.5)

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futs = [
                    ex.submit(
                        query_task, args.port, t,
                        loop_depth=depth, loop_cd_omega=omega,
                        reasoning_budget=args.reasoning_budget, max_tokens=args.max_tokens,
                    )
                    for t in all_tasks
                ]
                for idx, fut in enumerate(futs, 1):
                    r = fut.result()
                    arm_recs.append(r)
                    print(
                        f"  [{arm}] {idx:2d}/{len(all_tasks)} {r['id']:18s} pass={str(r['passed']):5s} "
                        f"think={r['think_tokens_est']:5d} pred={r['predicted_n']:5d} tok/s={r['tok_s']:6.1f} wall={r['wall_s']:5.1f}s",
                        flush=True,
                    )
            arm_wall = time.monotonic() - t_arm
            print(f"<<< Finished arm={arm} in {arm_wall:.1f}s", flush=True)
        finally:
            p.terminate()
            try:
                p.wait(timeout=15)
            except Exception:
                p.kill()
            time.sleep(2.5)
        records[arm] = arm_recs

    # Summarize per-arm and paired vs t1
    summary: Dict[str, Any] = {"spec_draft_n_max": args.spec_draft_n_max, "reasoning_budget": args.reasoning_budget, "arms": {}, "paired_vs_t1": {}}
    for arm, recs in records.items():
        s_obj: Dict[str, Any] = {}
        for sub_name, sub in [
            ("overall", recs),
            ("agentic_planner", [r for r in recs if r["suite"] == "agentic_planner"]),
            ("humanevalfix", [r for r in recs if r["suite"] == "humanevalfix"]),
        ]:
            thinks = [r["think_tokens_est"] for r in sub]
            preds = [r["predicted_n"] for r in sub]
            kvs = [r["kv_total_tokens"] for r in sub]
            walls = [r["wall_s"] for r in sub]
            s_obj[sub_name] = {
                "passed": sum(int(r["passed"]) for r in sub),
                "total": len(sub),
                "pct": round(100.0 * sum(int(r["passed"]) for r in sub) / max(len(sub), 1), 2),
                "mean_think_tok": round(statistics.mean(thinks), 1),
                "median_think_tok": round(statistics.median(thinks), 1),
                "mean_pred_tok": round(statistics.mean(preds), 1),
                "mean_kv_tokens": round(statistics.mean(kvs), 1),
                "mean_wall_s": round(statistics.mean(walls), 2),
                "total_wall_s": round(sum(walls), 1),
                "mean_tok_s": round(statistics.mean(r["tok_s"] for r in sub), 2),
            }
        summary["arms"][arm] = s_obj

    if "t1" in records:
        by_id_t1 = {r["id"]: r for r in records["t1"]}
        for arm in arms:
            if arm == "t1":
                continue
            comp: Dict[str, Any] = {}
            for sub_name in ("overall", "agentic_planner", "humanevalfix"):
                sub = [r for r in records[arm] if sub_name == "overall" or r["suite"] == sub_name]
                shorter = sum(1 for r in sub if r["think_tokens_est"] < by_id_t1[r["id"]]["think_tokens_est"])
                longer = sum(1 for r in sub if r["think_tokens_est"] > by_id_t1[r["id"]]["think_tokens_est"])
                wins = sum(1 for r in sub if r["passed"] and not by_id_t1[r["id"]]["passed"])
                losses = sum(1 for r in sub if (not r["passed"]) and by_id_t1[r["id"]]["passed"])
                t1_mt = summary["arms"]["t1"][sub_name]["mean_think_tok"]
                ar_mt = summary["arms"][arm][sub_name]["mean_think_tok"]
                t1_med = summary["arms"]["t1"][sub_name]["median_think_tok"]
                ar_med = summary["arms"][arm][sub_name]["median_think_tok"]
                comp[sub_name] = {
                    "mean_think_delta_pct": round(100.0 * (ar_mt - t1_mt) / max(t1_mt, 1e-6), 2),
                    "median_think_delta_pct": round(100.0 * (ar_med - t1_med) / max(t1_med, 1e-6), 2),
                    "shorter": shorter,
                    "longer": longer,
                    "sign_test_p": round(binom_two_sided_p(shorter, shorter + longer), 5),
                    "acc_wins": wins,
                    "acc_losses": losses,
                    "mcnemar_p": round(binom_two_sided_p(wins, wins + losses), 5),
                }
            summary["paired_vs_t1"][arm] = comp

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print("\n=== 17B-3 STRUCTURED PLANNING & BUG-REPAIR SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
