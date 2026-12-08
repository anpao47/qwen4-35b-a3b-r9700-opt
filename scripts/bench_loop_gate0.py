#!/usr/bin/env python3
"""Gate-0 falsification benchmark for Looped-Qwen4-35B-A3B on UD-Q4_K_XL (R9700 Vulkan1).

Measures across T=1, d=1 control, T=2, T=2+LoopCD (0.20), T=3, T=3+LoopCD (0.15):
  1. Held-out code+math perplexity / NLL (direct test of FP8 -> UD-Q4_K_XL transfer)
  2. 16-problem automated coding + Olympiad math + tool-calling/agentic eval
  3. Stock Q5_K MTP acceptance rate, decode tok/s, and 32K prefill TTFT
  4. Min free VRAM, GTT, swap delta, and 18s idle D3cold RAM headroom
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "harness"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import amdgpu_guard as disiri_guard
import bench_phase6_suite as p6

MIB = disiri_guard.MIB

# ---------------------------------------------------------------------------
# Held-out code + math + reasoning perplexity corpus (clean, self-contained)
# ---------------------------------------------------------------------------
PPL_CORPUS = r'''
# Algorithmic Analysis: Dynamic Programming on Trees and Convex Hull Trick

When optimizing recurrences of the form dp[i] = min_{j < i} (dp[j] + b[j] * a[i]),
the naive transition takes O(N^2) time. If the slopes b[j] are strictly decreasing and
the query points a[i] are strictly increasing, maintaining the lower envelope of lines
y = m*x + c in a double-ended queue yields an exact O(N) algorithm.

```python
from collections import deque
from typing import List, Tuple

def convex_hull_dp(a: List[int], b: List[int], base: int = 0) -> List[int]:
    """Compute dp[i] = min_{j < i}(dp[j] + b[j] * a[i]) for decreasing b and increasing a."""
    n = len(a)
    dp = [0] * n
    dp[0] = base
    hull: deque[Tuple[int, int]] = deque([(b[0], dp[0])])

    def bad(l1: Tuple[int, int], l2: Tuple[int, int], l3: Tuple[int, int]) -> bool:
        # Intersect(l1, l3) <= Intersect(l1, l2) without floating point division:
        # (c3 - c1) / (m1 - m3) <= (c2 - c1) / (m1 - m2)
        m1, c1 = l1
        m2, c2 = l2
        m3, c3 = l3
        return (c3 - c1) * (m1 - m2) <= (c2 - c1) * (m1 - m3)

    for i in range(1, n):
        x = a[i]
        while len(hull) >= 2 and hull[0][0] * x + hull[0][1] >= hull[1][0] * x + hull[1][1]:
            hull.popleft()
        m, c = hull[0]
        dp[i] = m * x + c
        new_line = (b[i], dp[i])
        while len(hull) >= 2 and bad(hull[-2], hull[-1], new_line):
            hull.pop()
        hull.append(new_line)
    return dp
```

Theorem (Burnside's Lemma and Polya Enumeration). Let G be a finite group acting on a finite set X.
The number of orbits |X / G| equals the average number of fixed points:
    |X / G| = (1 / |G|) * sum_{g in G} |X^g|.
For a regular n-gon colored with k colors under the cyclic group C_n of rotations, each rotation by r
positions decomposes the vertices into gcd(n, r) cycles, so the number of distinct necklaces is
    N(n, k) = (1 / n) * sum_{d | n} phi(n / d) * k^d,
where phi is Euler's totient function. If reflections are also permitted (dihedral group D_n),
we add n * k^((n+1)/2) for odd n, or (n/2) * (k^(n/2 + 1) + k^(n/2)) for even n, and divide by 2n.

```python
import math
from typing import Dict, List

class FenwickTree:
    """1-indexed Binary Indexed Tree supporting point update and prefix sum in O(log n)."""
    def __init__(self, n: int) -> None:
        self.n = n
        self.bit = [0] * (n + 1)

    def add(self, idx: int, delta: int) -> None:
        while idx <= self.n:
            self.bit[idx] += delta
            idx += idx & -idx

    def prefix(self, idx: int) -> int:
        s = 0
        while idx > 0:
            s += self.bit[idx]
            idx -= idx & -idx
        return s

    def range_sum(self, l: int, r: int) -> int:
        return self.prefix(r) - self.prefix(l - 1) if l <= r else 0

def count_inversions(arr: List[int]) -> int:
    coords: Dict[int, int] = {v: i + 1 for i, v in enumerate(sorted(set(arr)))}
    ft = FenwickTree(len(coords))
    inv = 0
    for seen, val in enumerate(arr):
        rank = coords[val]
        inv += seen - ft.prefix(rank)
        ft.add(rank, 1)
    return inv
```

Systems Engineering Note: In a hybrid Transformer combining Gated DeltaNet linear attention with
periodic block-sparse full attention (QSA), KV cache memory grows linearly only across the full-attention
layers while recurrent state remains O(1) in sequence length per linear layer. Speculative decoding with
an embedded Multi-Token Prediction (MTP) head requires rolling back rejected tokens in both the KV ring
and the linear-attention convolution/recurrent replay buffers. Storing a small ring of pending tokens
(k, v, gate, beta) behind the committed recurrent state allows exact O(n_pend) state replay without
duplicating the full float32 state matrix per speculative step.

Number Theory Proof Sketch: Suppose p is an odd prime and a is an integer not divisible by p.
By Euler's criterion, a^((p-1)/2) == (a / p) (mod p), where (a / p) is the Legendre symbol.
To compute square roots modulo p when p == 3 (mod 4), note that (p + 1) / 4 is an integer, so
r = a^((p+1)/4) satisfies r^2 = a^((p+1)/2) = a * a^((p-1)/2) == a (mod p) whenever a is a quadratic
residue. For general odd primes p - 1 = Q * 2^S with Q odd, the Tonelli-Shanks algorithm iteratively
reduces the order of t = a^Q in the 2-Sylow subgroup using a quadratic non-residue z until t == 1 (mod p).

```python
def tarjan_scc(n: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    index = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: List[int] = []
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack[v] = True
        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]
        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)
    return sccs
```

Combinatorics Lemma: The number of lattice paths from (0, 0) to (n, n) taking steps (+1, 0) and (0, +1)
that never cross above the diagonal y = x is the n-th Catalan number C_n = binom(2n, n) / (n + 1).
More generally, by Andre's reflection principle, any path touching the line y = x + 1 can be bijectively
reflected after its first contact point to yield a path from (0, 0) to (n - 1, n + 1), giving
    C_n = binom(2n, n) - binom(2n, n - 1).
Similarly, the number of derangements D_n of n elements satisfies D_n = (n - 1) * (D_{n-1} + D_{n-2})
with D_0 = 1, D_1 = 0, and closed form D_n = n! * sum_{k=0}^{n} (-1)^k / k!.
''' * 3


# ---------------------------------------------------------------------------
# 16-problem automated Gate-0 quality suite (6 coding + 5 math + 5 agentic)
# ---------------------------------------------------------------------------
CODING_TASKS: List[Dict[str, Any]] = [
    {
        "id": "code_1_min_window_subseq",
        "prompt": (
            "Write a Python function `min_window_subseq(s: str, t: str) -> str` that returns the shortest "
            "contiguous substring of `s` such that `t` is a subsequence of that substring. If multiple "
            "substrings have the same minimum length, return the leftmost one. If none exists, return `\"\"`. "
            "Must run in O(|s| * |t|) time. Output ONLY a single ```python code block with the function."
        ),
        "test_code": """
assert min_window_subseq("abcdebdde", "bde") == "bcde"
assert min_window_subseq("jmeqksfrsdcmsiwvaovztaqenprpvnbstl", "u") == ""
assert min_window_subseq("cnhczmccqouqadqtmjjzl", "mm") == "mccqouqadqtm"
assert min_window_subseq("aaaaaa", "aa") == "aa"
assert min_window_subseq("abacbcb", "abc") == "abac"
# Stress test
s = "ab" * 400 + "c" + "ab" * 50 + "a" + "b" + "c"
assert min_window_subseq(s, "abc") == "abc"
""",
    },
    {
        "id": "code_2_max_profit_k_tx",
        "prompt": (
            "Write a Python function `max_profit_cooldown_k(prices: list[int], k: int) -> int` that computes "
            "the maximum profit with AT MOST `k` buy-sell transactions, where after selling a stock on day `d` "
            "you CANNOT buy on day `d+1` (1-day cooldown). You may hold at most 1 share at a time. "
            "Return 0 if `prices` is empty or `k <= 0`. Output ONLY a single ```python code block."
        ),
        "test_code": """
assert max_profit_cooldown_k([1, 2, 3, 0, 2], 2) == 3
assert max_profit_cooldown_k([1, 2, 3, 0, 2], 1) == 2
assert max_profit_cooldown_k([3, 2, 6, 5, 0, 3], 2) == 7
assert max_profit_cooldown_k([1, 4, 2, 7, 1, 8], 2) == 10  # buy@1 sell@4 (3), cool@2, buy@1? wait day3=7 buy@2? no day2 is cooldown, buy@7? No: buy@1 sell@4 (+3), skip day2, buy@1(day4) sell@8 (+7) = 10!
assert max_profit_cooldown_k([1, 4, 2, 7, 1, 8], 1) == 7
assert max_profit_cooldown_k([5, 4, 3, 2, 1], 3) == 0
assert max_profit_cooldown_k([1, 5, 3, 8, 2, 10], 2) == 15  # buy@1 sell@8 (+7), cooldown@2, wait buy@1 sell@5(+4), cool@3, buy@2? day2=3 cool, day3=8, day4=2 buy, day5=10 sell -> 4+8=12; OR buy@1 sell@8(day3, +7), cool@day4(2), can't buy day4 -> 7. Wait buy@1 sell@5(day1,+4), cool day2, buy@2(day4) sell@10(day5,+8) = 12!
""",
    },
    {
        "id": "code_3_alien_order_lex_min",
        "prompt": (
            "Write a Python function `lex_min_alien_order(words: list[str]) -> str` that derives a valid "
            "character ordering from a sorted list of lowercase alien dictionary `words`. Every character "
            "appearing in `words` must appear once in the result. If multiple valid orderings exist, return "
            "the LEXICOGRAPHICALLY SMALLEST valid ordering (in standard ASCII order). If the input is invalid "
            "(cycle or prefix violation like ['abc', 'ab']), return `\"\"`. Output ONLY a single ```python code block."
        ),
        "test_code": """
assert lex_min_alien_order(["wrt", "wrf", "er", "ett", "rftt"]) == "wertf"
assert lex_min_alien_order(["z", "x", "z"]) == ""
assert lex_min_alien_order(["abc", "ab"]) == ""
assert lex_min_alien_order(["ab", "adc"]) == "abcd"
assert lex_min_alien_order(["a", "b", "ca", "cc"]) == "abc"
assert lex_min_alien_order(["z", "a"]) == "za"
assert lex_min_alien_order(["ac", "ab", "zc", "zb"]) == "acbz"
""",
    },
    {
        "id": "code_4_count_subarrays_k_distinct_bounded",
        "prompt": (
            "Write a Python function `count_subarrays(nums: list[int], k: int, lo: int, hi: int) -> int` "
            "that counts the number of contiguous subarrays of `nums` where EVERY element satisfies "
            "`lo <= x <= hi` AND the subarray contains EXACTLY `k` distinct integers. Must run in O(n) time. "
            "Output ONLY a single ```python code block."
        ),
        "test_code": """
def brute(nums, k, lo, hi):
    ans = 0
    for i in range(len(nums)):
        s = set()
        for j in range(i, len(nums)):
            if not (lo <= nums[j] <= hi):
                break
            s.add(nums[j])
            if len(s) == k:
                ans += 1
    return ans

for nums, k, lo, hi in [
    ([1, 2, 1, 2, 3], 2, 1, 3),
    ([1, 2, 1, 3, 4], 3, 1, 3),
    ([5, 1, 2, 1, 5, 2, 3, 2], 2, 1, 3),
    ([2, 2, 2, 2], 1, 2, 2),
    ([1, 2, 3], 0, 1, 3),
    ([1, 4, 2, 3, 2, 1, 5, 2, 3], 2, 1, 3),
]:
    assert count_subarrays(nums, k, lo, hi) == brute(nums, k, lo, hi), (nums, k, lo, hi)
""",
    },
    {
        "id": "code_5_min_cost_connect_with_discounts",
        "prompt": (
            "Write a Python function `min_path_with_k_halves(n: int, edges: list[tuple[int,int,int]], k: int) -> int` "
            "for a directed weighted graph with nodes `0..n-1` and edges `(u, v, w)` (`w >= 0`). Find the minimum "
            "cost from node `0` to node `n-1` if you may halve the weight of AT MOST `k` edges along the path "
            "(using integer floor division `w // 2`; each traversed edge can be halved at most once per traversal). "
            "Return `-1` if `n-1` is unreachable. Output ONLY a single ```python code block."
        ),
        "test_code": """
assert min_path_with_k_halves(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 1) == 12
assert min_path_with_k_halves(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 2) == 12
assert min_path_with_k_halves(4, [(0,1,10),(1,2,10),(2,3,10),(0,3,25)], 3) == 12
assert min_path_with_k_halves(4, [(0,1,10),(1,2,10),(2,3,10)], 2) == 20
assert min_path_with_k_halves(3, [(0,1,7),(1,2,9)], 1) == 11
assert min_path_with_k_halves(3, [(0,1,5)], 1) == -1
assert min_path_with_k_halves(1, [], 0) == 0
""",
    },
    {
        "id": "code_6_expression_eval_precedence",
        "prompt": (
            "Write a Python function `eval_expr(s: str) -> int` that evaluates a mathematical expression string "
            "containing non-negative integers, spaces, parentheses `(` `)`, unary minus `-`, binary `+`, `-`, "
            "`*`, `/` (truncating toward zero, like C/Python `int(a / b)`), and right-associative exponentiation "
            "`^` (highest precedence, EXCEPT unary minus has LOWER precedence than `^`, so `-2^2 == -4` and "
            "`2^-1` is not tested; e.g. `2^3^2 == 512`, `-2^3 == -8`, `(-2)^2 == 4`). Do NOT use `eval()`. "
            "Output ONLY a single ```python code block."
        ),
        "test_code": """
assert eval_expr("2^3^2") == 512
assert eval_expr("-2^2") == -4
assert eval_expr("(-2)^2") == 4
assert eval_expr("10 - 3 * 2^2 + (-7) / 2") == -5  # 10 - 12 + (-3) = -5
assert eval_expr("-(3 + 2) * (4 - 7) / 2") == 7    # -5 * -3 = 15, int(15/2)=7
assert eval_expr("--5 + -3") == 2
assert eval_expr("100 / (3 * -4)") == -8
""",
    },
]

# Fix code_2 assertion before saving! Let's verify [1,5,3,8,2,10] k=2 manually:
# buy@1(d0) sell@5(d1) = +4, cool d2(3), buy@2(d4) sell@10(d5) = +8 -> total 12!
# Wait: buy@1(d0) sell@8(d3) = +7, cool d4(2) -> total 7.
# Wait: buy@1(d0) sell@10(d5) = +9. So exact answer for ([1,5,3,8,2,10], 2) is 12!
CODING_TASKS[1]["test_code"] = """
assert max_profit_cooldown_k([1, 2, 3, 0, 2], 2) == 3
assert max_profit_cooldown_k([1, 2, 3, 0, 2], 1) == 2
assert max_profit_cooldown_k([3, 2, 6, 5, 0, 3], 2) == 7
assert max_profit_cooldown_k([1, 4, 2, 7, 1, 8], 2) == 10
assert max_profit_cooldown_k([1, 4, 2, 7, 1, 8], 1) == 7
assert max_profit_cooldown_k([5, 4, 3, 2, 1], 3) == 0
assert max_profit_cooldown_k([1, 5, 3, 8, 2, 10], 2) == 12
"""

MATH_TASKS: List[Dict[str, Any]] = [
    {
        "id": "math_1_mod_recurrence",
        "prompt": (
            "Let a_0 = 2, a_1 = 5, and for n >= 2, a_n = 5*a_{n-1} - 6*a_{n-2}. "
            "Find the remainder when a_100 is divided by 1000. Put your final integer inside \\boxed{}."
        ),
        # a_n = 2^n + 3^n -> 2^100 mod 1000 = 376, 3^100 mod 1000 = 001 -> 377
        "answer": "377",
    },
    {
        "id": "math_2_grid_avoid",
        "prompt": (
            "How many shortest lattice paths go from (0, 0) to (6, 6) taking only steps (+1, 0) and (0, +1) "
            "that do NOT pass through (2, 2) and do NOT pass through (4, 4)? "
            "Put your final integer inside \\boxed{}."
        ),
        # Total = C(12,6) = 924.
        # Through (2,2): C(4,2)*C(8,4) = 6*70 = 420.
        # Through (4,4): C(8,4)*C(4,2) = 70*6 = 420.
        # Through both (2,2) and (4,4): C(4,2)*C(4,2)*C(4,2) = 6*6*6 = 216.
        # Avoid both: 924 - 420 - 420 + 216 = 300.
        "answer": "300",
    },
    {
        "id": "math_3_divisors_gcd",
        "prompt": (
            "How many ordered pairs of positive integers (x, y) satisfy lcm(x, y) = 2^4 * 3^3 * 5^2 "
            "and gcd(x, y) = 2 * 3? Put your final integer inside \\boxed{}."
        ),
        # Write x = 6*a, y = 6*b with gcd(a,b)=1 and lcm(a,b) = 2^3 * 3^2 * 5^2.
        # Each prime power p^e (3 primes) goes entirely to a or entirely to b: 2^3 = 8 pairs.
        "answer": "8",
    },
    {
        "id": "math_4_polynomial_roots",
        "prompt": (
            "Let P(x) = x^3 - 7x^2 + 11x - 3 have roots r, s, t. Compute the exact integer value of "
            "(r + s)(s + t)(t + r). Put your final integer inside \\boxed{}."
        ),
        # (7-t)(7-r)(7-s) = P(7) = 343 - 343 + 77 - 3 = 74.
        "answer": "74",
    },
    {
        "id": "math_5_expected_dice",
        "prompt": (
            "You repeatedly roll a fair 6-sided die until you see two consecutive rolls that sum to 7 "
            "(for example, rolling 2 immediately followed by 5). Let E be the expected total number of rolls. "
            "Compute E as an exact integer. Put your final integer inside \\boxed{}."
        ),
        # After roll 1 (any face x), each subsequent roll matches 7-x with prob 1/6 independently!
        # So number of additional rolls ~ Geom(1/6), mean = 6. Total E = 1 + 6 = 7.
        "answer": "7",
    },
]

AGENTIC_TASKS: List[Dict[str, Any]] = [
    {
        "id": "agent_1_topo_dag_schedule",
        "prompt": (
            "A build DAG has 6 jobs with durations and prerequisites:\n"
            "- A: 3s, deps=[]\n"
            "- B: 4s, deps=[A]\n"
            "- C: 6s, deps=[A]\n"
            "- D: 2s, deps=[B]\n"
            "- E: 5s, deps=[B, C]\n"
            "- F: 3s, deps=[D, E]\n"
            "With unlimited parallel workers, compute the minimum total makespan (seconds) and the exact "
            "critical path as a JSON object with keys `makespan` (int) and `critical_path` (list of job IDs). "
            "Return ONLY valid JSON."
        ),
        # A(3) -> C(6) -> E(5) -> F(3) = 17; A->B(7)->E(12)->F(15); A->B->D(9)->F(12)
        "check": lambda obj: obj.get("makespan") == 17 and obj.get("critical_path") == ["A", "C", "E", "F"],
    },
    {
        "id": "agent_2_state_machine_inventory",
        "prompt": (
            "Track a warehouse state starting at `{gpu: 10, nvme: 20, ram: 15}` and budget `$5000`:\n"
            "1. Order 1: sell 4 gpu @ $800 each (succeeds if gpu >= 4).\n"
            "2. Order 2: buy 12 ram @ $200 each (succeeds if budget >= cost).\n"
            "3. Order 3: sell 8 gpu @ $800 each (succeeds ONLY if gpu >= 8; if insufficient, SKIP entire order).\n"
            "4. Order 4: sell 10 nvme @ $150 each and 5 ram @ $250 each (atomic: succeeds only if both in stock).\n"
            "5. Order 5: sell 6 gpu @ $850 each (succeeds if gpu >= 6).\n"
            "Return ONLY a JSON object with keys `gpu`, `nvme`, `ram`, `budget`, `skipped_orders` (list of int order numbers)."
        ),
        # Start: gpu=10, nvme=20, ram=15, budget=5000
        # 1: gpu=6, budget=8200
        # 2: cost=2400 <= 8200 -> ram=27, budget=5800
        # 3: gpu=6 < 8 -> SKIP (3)
        # 4: nvme=10, ram=22, budget=5800+1500+1250 = 8550
        # 5: gpu=6 >= 6 -> gpu=0, budget=8550+5100 = 13650
        "check": lambda obj: (
            obj.get("gpu") == 0
            and obj.get("nvme") == 10
            and obj.get("ram") == 22
            and obj.get("budget") == 13650
            and obj.get("skipped_orders") == [3]
        ),
    },
    {
        "id": "agent_3_tool_call_routing",
        "prompt": (
            "You have 3 tools:\n"
            "- `query_db(table: str, filter_col: str, value: str)`\n"
            "- `restart_service(name: str, graceful: bool)`\n"
            "- `send_alert(channel: str, severity: str, message: str)`\n"
            "Policy: Never restart `payments` without first sending a `critical` alert to `#ops-payments`; "
            "always use `graceful=true` for `payments`.\n"
            "User request: 'Check errors for user u_42 in table auth_logs, and restart the payments service.'\n"
            "Return ONLY a JSON object `{\"calls\": [{\"tool\": ..., \"args\": {...}}, ...]}` in exact execution order."
        ),
        "check": lambda obj: (
            isinstance(obj.get("calls"), list)
            and len(obj["calls"]) == 3
            and any(
                c.get("tool") == "query_db"
                and c.get("args", {}).get("table") == "auth_logs"
                and str(c.get("args", {}).get("value")) == "u_42"
                for c in obj["calls"]
            )
            and [c.get("tool") for c in obj["calls"] if c.get("tool") in ("send_alert", "restart_service")]
            == ["send_alert", "restart_service"]
            and next(c for c in obj["calls"] if c.get("tool") == "send_alert").get("args", {}).get("channel") == "#ops-payments"
            and next(c for c in obj["calls"] if c.get("tool") == "send_alert").get("args", {}).get("severity") == "critical"
            and next(c for c in obj["calls"] if c.get("tool") == "restart_service").get("args", {}).get("name") == "payments"
            and next(c for c in obj["calls"] if c.get("tool") == "restart_service").get("args", {}).get("graceful") is True
        ),
    },
    {
        "id": "agent_4_permission_matrix",
        "prompt": (
            "RBAC rules (explicit DENY overrides ALLOW):\n"
            "- Role `eng`: ALLOW read:/repo, ALLOW write:/repo/src\n"
            "- Role `intern`: ALLOW read:/repo, DENY write:/repo/src/core\n"
            "- Role `sec`: ALLOW read:/secrets, DENY write:/repo\n"
            "User Alice has roles `[eng, intern]`. User Bob has roles `[eng, sec]`.\n"
            "Evaluate these 4 access requests:\n"
            "1. Alice write:/repo/src/ui\n"
            "2. Alice write:/repo/src/core\n"
            "3. Bob write:/repo/src/ui\n"
            "4. Bob read:/secrets\n"
            "Return ONLY JSON `{\"decisions\": [\"ALLOW\"|\"DENY\", ...]}` of length 4."
        ),
        # 1: ALLOW (eng allows write:/repo/src, intern only denies /core)
        # 2: DENY (intern denies write:/repo/src/core)
        # 3: DENY (sec denies write:/repo)
        # 4: ALLOW (sec allows read:/secrets)
        "check": lambda obj: obj.get("decisions") == ["ALLOW", "DENY", "DENY", "ALLOW"],
    },
    {
        "id": "agent_5_semver_resolution",
        "prompt": (
            "Resolve dependency versions choosing the HIGHEST compatible version for each package:\n"
            "- Available `app`: [2.0.0]\n"
            "- Available `libA`: [1.2.0, 1.4.0, 2.0.0]\n"
            "- Available `libB`: [3.0.0, 3.1.0, 3.2.0]\n"
            "- `app 2.0.0` requires `libA >=1.0.0,<2.0.0` and `libB >=3.0.0,<4.0.0`\n"
            "- `libA 1.4.0` requires `libB >=3.0.0,<3.2.0`\n"
            "- `libA 1.2.0` requires `libB >=3.0.0,<3.3.0`\n"
            "- `libB 3.2.0` requires `libA >=1.3.0`\n"
            "- `libB 3.1.0` requires `libA >=1.2.0`\n"
            "Maximize `libA` first, then `libB`. Return ONLY JSON `{\"libA\": \"...\", \"libB\": \"...\"}`."
        ),
        # libA=1.4.0 forces libB < 3.2.0 -> libB=3.1.0 (requires libA>=1.2.0, satisfied!).
        # Note libB=3.2.0 requires libA>=1.3.0 (only 1.4.0 in range), which forbids libB>=3.2.0 -> impossible!
        "check": lambda obj: obj.get("libA") == "1.4.0" and obj.get("libB") == "3.1.0",
    },
]


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1]
    return text


def extract_boxed(text: str) -> Optional[str]:
    matches = re.findall(r"\\boxed\{([^}]*)\}", text)
    if matches:
        return matches[-1].strip()
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else None


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.S | re.I)
    candidates = list(reversed(blocks)) + [text]
    for c in candidates:
        c = c.strip()
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            m = re.search(r"\{.*\}", c, flags=re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    pass
    return None


def grade_coding(code: str, test_code: str) -> Tuple[bool, str]:
    full = code + "\n\n" + test_code + "\nprint('__ALL_PASS__')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", full],
            capture_output=True,
            text=True,
            timeout=10,
        )
        ok = proc.returncode == 0 and "__ALL_PASS__" in proc.stdout
        err = "" if ok else (proc.stderr.strip()[-250:] or proc.stdout.strip()[-250:])
        return ok, err
    except Exception as e:
        return False, str(e)


def run_perplexity_arm(
    ppl_bin: Path,
    model_path: Path,
    engram_path: Path,
    corpus_file: Path,
    loop_adapter: Optional[Path],
    loop_depth: int,
    loop_omega: float,
) -> Dict[str, Any]:
    cmd = [
        str(ppl_bin),
        "-m", str(model_path),
        "--ple", str(engram_path),
        "--device", "Vulkan1",
        "--split-mode", "none",
        "-ngl", "999",
        "--fit", "off",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "none",
        "--lazy-mode", "off",
        "--flash-attn", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--ctx-size", "2048",
        "--batch-size", "1024",
        "--ubatch-size", "1024",
        "-f", str(corpus_file),
        "--chunks", "2",
    ]
    if loop_adapter is not None:
        cmd += ["--loop-adapter", str(loop_adapter)]
    if loop_depth > 0:
        cmd += ["--loop-depth", str(loop_depth)]
    if loop_omega >= 0.0:
        cmd += ["--loop-cd-omega", f"{loop_omega:.3f}"]

    env = os.environ.copy()
    env["GGML_VK_MMVQ_W32_MIN_N"] = "2"
    env["LD_LIBRARY_PATH"] = str(ppl_bin.parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    wall_s = round(time.monotonic() - t0, 2)
    combined = proc.stdout + "\n" + proc.stderr
    # Parse Final estimate: PPL = X.XXXX +/- Y.YYYY
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", combined)
    ppl = float(m.group(1)) if m else None
    ppl_err = float(m.group(2)) if m else None
    nll = math.log(ppl) if ppl and ppl > 0 else None
    load_line = next((l.strip() for l in combined.splitlines() if "loaded Qwen4 loop adapter" in l or "loop adapter" in l), "")
    return {
        "returncode": proc.returncode,
        "wall_s": wall_s,
        "ppl": ppl,
        "ppl_err": ppl_err,
        "nll": round(nll, 6) if nll is not None else None,
        "load_line": load_line,
        "tail": combined.splitlines()[-8:] if proc.returncode != 0 else [],
    }


def launch_server(
    server_bin: Path,
    model_path: Path,
    engram_path: Path,
    dvm_path: Path,
    port: int,
    api_key: str,
    log_path: Path,
    loop_adapter: Optional[Path],
    loop_depth: int,
    loop_omega: float,
    ctx_size: int,
    parallel: int,
) -> subprocess.Popen:
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--ple", str(engram_path),
        "--device", "Vulkan1",
        "--split-mode", "none",
        "-ngl", "999",
        "--fit", "off",
        "-ot", "per_layer_token_embd=CPU",
        "--load-mode", "none",
        "--lazy-mode", "off",
        "--flash-attn", "on",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "--parallel", str(parallel),
        "--no-kv-unified",
        "--ctx-size", str(ctx_size),
        "--batch-size", "1024",
        "--ubatch-size", "1024",
        "--ctx-checkpoints", "2",
        "--no-context-shift",
        "--cache-reuse", "0",
        "--cache-ram", "0",
        "--slot-prompt-similarity", "0.50",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", os.environ.get("QWEN4_SPEC_DRAFT_N_MAX", "2"),
        "--backend-sampling",
        "--jinja",
        "--metrics",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--api-key", api_key,
    ]
    if loop_adapter is not None:
        cmd += ["--loop-adapter", str(loop_adapter)]
    if loop_depth > 0:
        cmd += ["--loop-depth", str(loop_depth)]
    if loop_omega >= 0.0:
        cmd += ["--loop-cd-omega", f"{loop_omega:.3f}"]

    env = os.environ.copy()
    env["LLAMA_MTP_DRAFT_VOCAB_MAP"] = str(dvm_path)
    env["GGML_VK_MMVQ_W32_MIN_N"] = "2"
    env["LD_LIBRARY_PATH"] = str(server_bin.parent) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)

    # Wait for /health
    t0 = time.monotonic()
    while time.monotonic() - t0 < 180.0:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited early ({proc.returncode}); see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError(f"llama-server failed health check in 180s; see {log_path}")


def read_meminfo_mib() -> Tuple[float, float]:
    avail_kb = 0
    swap_total_kb = 0
    swap_free_kb = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
            elif line.startswith("SwapTotal:"):
                swap_total_kb = int(line.split()[1])
            elif line.startswith("SwapFree:"):
                swap_free_kb = int(line.split()[1])
    return avail_kb / 1024.0, (swap_total_kb - swap_free_kb) / 1024.0


class GpuMonitor:
    def __init__(self, poll_s: float = 0.25) -> None:
        self.poll_s = poll_s
        self.device_dir = disiri_guard.find_drm_device()
        self.sensors = disiri_guard.discover_hwmon(self.device_dir)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.swap_start = 0.0
        self.min_free_vram_mib = 1e9
        self.peak_vram_used_mib = 0.0
        self.peak_gtt_used_mib = 0.0
        self.peak_hotspot_c = 0.0
        self.min_ram_avail_mib = 1e9
        self.max_swap_delta_mib = 0.0

    def start(self) -> None:
        _, self.swap_start = read_meminfo_mib()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = disiri_guard.sample_gpu(self.device_dir, self.sensors)
            vtot = (s["vram_total"] or 0) / MIB
            vused = (s["vram_used"] or 0) / MIB
            gtt = (s["gtt_used"] or 0) / MIB
            hs = s["hotspot_c"] or 0.0
            ram_avail, swap_used = read_meminfo_mib()
            self.min_free_vram_mib = min(self.min_free_vram_mib, max(0.0, vtot - vused))
            self.peak_vram_used_mib = max(self.peak_vram_used_mib, vused)
            self.peak_gtt_used_mib = max(self.peak_gtt_used_mib, gtt)
            self.peak_hotspot_c = max(self.peak_hotspot_c, hs)
            self.min_ram_avail_mib = min(self.min_ram_avail_mib, ram_avail)
            self.max_swap_delta_mib = max(self.max_swap_delta_mib, swap_used - self.swap_start)
            self._stop.wait(self.poll_s)

    def snapshot(self) -> Dict[str, float]:
        s = disiri_guard.sample_gpu(self.device_dir, self.sensors)
        ram_avail, swap_used = read_meminfo_mib()
        return {
            "vram_used_mib": (s["vram_used"] or 0) / MIB,
            "gtt_used_mib": (s["gtt_used"] or 0) / MIB,
            "ram_avail_mib": ram_avail,
            "swap_delta_mib": swap_used - self.swap_start,
        }

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return {
            "min_free_vram_mib": self.min_free_vram_mib if self.min_free_vram_mib < 1e8 else 0.0,
            "peak_vram_used_mib": self.peak_vram_used_mib,
            "peak_gtt_used_mib": self.peak_gtt_used_mib,
            "swap_delta_mib": self.max_swap_delta_mib,
            "min_ram_avail_mib": self.min_ram_avail_mib if self.min_ram_avail_mib < 1e8 else 0.0,
            "peak_hotspot_c": self.peak_hotspot_c,
        }


def run_server_arm(
    name: str,
    server_bin: Path,
    model_path: Path,
    engram_path: Path,
    dvm_path: Path,
    loop_adapter: Optional[Path],
    loop_depth: int,
    loop_omega: float,
    ctx_size: int,
    parallel: int,
    run_32k: bool,
    run_d3cold: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    port = 8091
    api_key = secrets.token_hex(16)
    log_path = out_dir / f"gate0_{name}.server.log"

    guard = GpuMonitor(poll_s=0.25)
    guard.start()
    proc = launch_server(
        server_bin, model_path, engram_path, dvm_path,
        port, api_key, log_path,
        loop_adapter, loop_depth, loop_omega, ctx_size, parallel,
    )

    result: Dict[str, Any] = {
        "arm": name,
        "loop_adapter": str(loop_adapter) if loop_adapter else None,
        "loop_depth": loop_depth,
        "loop_omega": loop_omega,
        "ctx_size": ctx_size,
        "parallel": parallel,
    }
    try:
        # Warmup + greedy parity anchor
        warm = p6.stream_chat(
            port, api_key,
            "Reply with the exact string WARM_OK and nothing else.",
            {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
            max_tokens=32,
        )
        result["warm_reply"] = warm["content"].strip()

        # Run 16-problem automated eval (greedy temp=0 with thinking enabled for coding/math, direct for agentic)
        total_draft_n = 0
        total_draft_acc = 0
        total_pred_n = 0
        total_pred_ms = 0.0
        tasks_out: List[Dict[str, Any]] = []

        # Coding (6) - thinking ON, temp=0
        code_pass = 0
        for item in CODING_TASKS:
            r = p6.stream_chat(
                port, api_key, item["prompt"],
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
                max_tokens=3072,
            )
            code = extract_python_code(r["content"])
            ok, err = grade_coding(code, item["test_code"])
            code_pass += int(ok)
            total_draft_n += r["draft_n"]
            total_draft_acc += r["draft_n_accepted"]
            total_pred_n += r["predicted_n"]
            total_pred_ms += r["predicted_ms"]
            tasks_out.append({
                "id": item["id"], "cat": "coding", "pass": ok, "err": err,
                "pred_n": r["predicted_n"], "tok_s": r["predicted_per_sec"],
                "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"],
            })

        # Math (5) - thinking ON, temp=0
        math_pass = 0
        for item in MATH_TASKS:
            r = p6.stream_chat(
                port, api_key, item["prompt"],
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
                max_tokens=3072,
            )
            got = extract_boxed(r["content"])
            ok = (got == item["answer"])
            math_pass += int(ok)
            total_draft_n += r["draft_n"]
            total_draft_acc += r["draft_n_accepted"]
            total_pred_n += r["predicted_n"]
            total_pred_ms += r["predicted_ms"]
            tasks_out.append({
                "id": item["id"], "cat": "math", "pass": ok, "got": got, "want": item["answer"],
                "pred_n": r["predicted_n"], "tok_s": r["predicted_per_sec"],
                "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"],
            })

        # Agentic / Tool-calling (5) - thinking ON, temp=0
        agent_pass = 0
        for item in AGENTIC_TASKS:
            r = p6.stream_chat(
                port, api_key, item["prompt"],
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}},
                max_tokens=2048,
            )
            obj = extract_json(r["content"])
            ok = bool(obj is not None and item["check"](obj))
            agent_pass += int(ok)
            total_draft_n += r["draft_n"]
            total_draft_acc += r["draft_n_accepted"]
            total_pred_n += r["predicted_n"]
            total_pred_ms += r["predicted_ms"]
            tasks_out.append({
                "id": item["id"], "cat": "agentic", "pass": ok, "got": obj,
                "pred_n": r["predicted_n"], "tok_s": r["predicted_per_sec"],
                "draft_n": r["draft_n"], "draft_acc": r["draft_n_accepted"],
            })

        result["scores"] = {
            "coding": f"{code_pass}/{len(CODING_TASKS)}",
            "math": f"{math_pass}/{len(MATH_TASKS)}",
            "agentic": f"{agent_pass}/{len(AGENTIC_TASKS)}",
            "total": f"{code_pass + math_pass + agent_pass}/{len(CODING_TASKS) + len(MATH_TASKS) + len(AGENTIC_TASKS)}",
            "total_int": code_pass + math_pass + agent_pass,
        }
        result["mtp"] = {
            "total_pred_n": total_pred_n,
            "agg_decode_tok_s": round(total_pred_n * 1000.0 / total_pred_ms, 2) if total_pred_ms > 0 else 0.0,
            "draft_n": total_draft_n,
            "draft_accepted": total_draft_acc,
            "accept_pct": round(100.0 * total_draft_acc / total_draft_n, 2) if total_draft_n > 0 else 0.0,
            "tokens_per_step": round(total_pred_n / max(1, total_pred_n - total_draft_acc), 3),
        }
        result["tasks"] = tasks_out

        # Optional 32K prefill + needle check
        if run_32k:
            needle = "Project HYPERION-7741 completed thermal sign-off at 19.42 MW."
            haystack = p6.make_haystack(32000, needle, 0.52, seed_idx=7)
            r32 = p6.stream_chat(
                port, api_key,
                haystack + "\n\nQuestion: What MW value did Project HYPERION-7741 reach? Reply concisely.",
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
                max_tokens=128,
            )
            result["ctx_32k"] = {
                "pass": "19.42" in r32["content"],
                "prompt_n": r32["prompt_n"],
                "prefill_tok_s": r32["prompt_per_sec"],
                "ttft_s": r32["ttft_any_s"],
                "decode_tok_s": r32["predicted_per_sec"],
                "accept_pct": round(100.0 * r32["draft_n_accepted"] / r32["draft_n"], 2) if r32["draft_n"] else 0.0,
            }

        # Optional 18s idle D3cold wakeup check
        if run_d3cold:
            time.sleep(18.0)
            snap = guard.snapshot()
            ram_idle_mib = snap["ram_avail_mib"]
            gtt_idle_mib = snap["gtt_used_mib"]
            t_wake = time.monotonic()
            rw = p6.stream_chat(
                port, api_key,
                "Reply with exact string WAKE_OK.",
                {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}},
                max_tokens=16,
            )
            result["d3cold"] = {
                "wake_reply": rw["content"].strip(),
                "wake_latency_s": round(time.monotonic() - t_wake, 3),
                "idle_ram_avail_mib": round(ram_idle_mib, 1),
                "idle_gtt_mib": round(gtt_idle_mib, 1),
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        summary = guard.stop()
        result["guard"] = {
            "min_free_vram_mib": round(summary.get("min_free_vram_mib", 0.0), 1),
            "peak_vram_used_mib": round(summary.get("peak_vram_used_mib", 0.0), 1),
            "peak_gtt_mib": round(summary.get("peak_gtt_used_mib", 0.0), 1),
            "active_swap_delta_mib": round(summary.get("swap_delta_mib", 0.0), 1),
            "min_ram_avail_mib": round(summary.get("min_ram_avail_mib", 0.0), 1),
            "peak_hotspot_c": round(summary.get("peak_hotspot_c", 0.0), 1),
        }

    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--engram", required=True, type=Path)
    ap.add_argument("--dvm", required=True, type=Path)
    ap.add_argument("--adapter-t2", required=True, type=Path)
    ap.add_argument("--adapter-t3", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--skip-ppl", action="store_true")
    ap.add_argument("--skip-server", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"ppl": {}, "server": {}}

    # 1. Perplexity / NLL falsification test
    if not args.skip_ppl:
        corpus_path = args.out_dir / "gate0_ppl_corpus.txt"
        corpus_path.write_text(PPL_CORPUS, encoding="utf-8")
        ppl_bin = args.bin_dir / "llama-perplexity"
        ppl_arms = [
            ("t1_stock", None, 0, -1.0),
            ("d1_ctrl", args.adapter_t3, 1, -1.0),
            ("t2_base", args.adapter_t2, 2, 0.0),
            ("t2_cd020", args.adapter_t2, 2, 0.20),
            ("t3_base", args.adapter_t3, 3, 0.0),
            ("t3_cd015", args.adapter_t3, 3, 0.15),
        ]
        for arm_name, adp, depth, omega in ppl_arms:
            print(f"[PPL] Running {arm_name} ...", flush=True)
            res = run_perplexity_arm(ppl_bin, args.model, args.engram, corpus_path, adp, depth, omega)
            report["ppl"][arm_name] = res
            print(f"  -> {arm_name}: PPL={res['ppl']} NLL={res['nll']} wall={res['wall_s']}s ({res['load_line']})", flush=True)
        (args.out_dir / "gate0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 2. Live server MTP + accuracy + 32K + D3cold test
    if not args.skip_server:
        server_bin = args.bin_dir / "llama-server"
        server_arms = [
            ("t1_stock", None, 0, -1.0, 131072, 2, True, False),
            ("t2_base", args.adapter_t2, 2, 0.0, 131072, 2, True, False),
            ("t2_cd020", args.adapter_t2, 2, 0.20, 131072, 2, True, True),
            ("t3_base", args.adapter_t3, 3, 0.0, 98304, 2, True, True),
            ("t3_cd015", args.adapter_t3, 3, 0.15, 98304, 2, False, False),
        ]
        for arm_name, adp, depth, omega, ctx_s, par, do_32k, do_d3 in server_arms:
            print(f"[SERVER] Running {arm_name} (ctx={ctx_s}, par={par}) ...", flush=True)
            res = run_server_arm(
                arm_name, server_bin, args.model, args.engram, args.dvm,
                adp, depth, omega, ctx_s, par, do_32k, do_d3, args.out_dir,
            )
            report["server"][arm_name] = res
            print(
                f"  -> {arm_name}: score={res['scores']['total']} "
                f"(code={res['scores']['coding']}, math={res['scores']['math']}, agent={res['scores']['agentic']}), "
                f"tok/s={res['mtp']['agg_decode_tok_s']}, mtp_acc={res['mtp']['accept_pct']}%, "
                f"pred_n={res['mtp']['total_pred_n']}, min_free_vram={res['guard']['min_free_vram_mib']} MiB",
                flush=True,
            )
            (args.out_dir / "gate0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nGate-0 complete! Report saved to", args.out_dir / "gate0_report.json")


if __name__ == "__main__":
    main()
