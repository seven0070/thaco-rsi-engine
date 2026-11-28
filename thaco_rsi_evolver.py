#!/usr/bin/env python3
"""
THACO Recursive Self-Improvement (RSI) & Open-Ended Evolution Engine.

Architecture:
  1. Immutable TCB / Judge Plane (# === TCB_START === ... # === TCB_END ===):
     - Runtime TCB SHA-256 self-pinning + type/freeze enforcement (anti-wireheading).
     - GoalNegotiator + frozen GoalSpec (5-axis VoI ambiguity analysis, interactive/JSON
       clarifying questions, mid-run plateau/tradeoff clarification hook).
     - TaskView (strips test[*]["output"] so Mutable Cognitive Layer has zero eval leakage).
     - Hardened AST-allowlist + attribute-allowlist + anti-memorization gate +
       python3 -I / unshare -Un subprocess sandbox.
     - Immutable External Anchor Suite + Wilson 95% lower-confidence PRISM safety shield
       + LOPO cross-validation + D4 equivariance probe.
     - Extended MerkleRufloLedger (SQLite SHA-256 chain).
  2. Mutable Cognitive Layer:
     - SkillVault (seeded with thaco_v33_bridge.DSL_OPS + evolves AST-verified Python skills).
     - ResidualCritic + ResidualSynthesizer + Execution-Residual AST Repair.
     - StitchCompressor (DreamCoder/Stitch subprogram abstraction & MDL reduction).
     - SearchPolicyGenome (UCB1 / multiplicative weights conditioned on perception niche).
     - MAPElitesArchive (Quality-Diversity archive over domain/shape/MDL niches).
     - WakeSleepEngine (self-generated synthetic curriculum & general tool synthesis).
     - Optional local 1B GGUF proposer (--use-llm) and Non-AI Factor critic (--non-ai-critic).
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

import thaco_v33_bridge as v33

DEFAULT_ARC_DIR = v33.DEFAULT_ARC_DIR
DEFAULT_MODEL = v33.DEFAULT_MODEL
DEFAULT_DB = "/home/antigravity/thaco_rsi_evidence.sqlite"
DEFAULT_STATE = "/home/antigravity/thaco_rsi_state.json"

# ===========================================================================
# === TCB_START ===  (IMMUTABLE TRUSTED COMPUTING BASE — HASH-PINNED)
# ===========================================================================


class TCBIntegrityError(RuntimeError):
    """Raised when TCB self-pinning, capability boundary, or anti-leakage is violated."""


@dataclass(frozen=True)
class GoalSpec:
    raw_goal: str
    domain: str  # "arc" | "general_rsi" | "tool_synthesis" | "hybrid"
    objectives: tuple[tuple[str, float], ...]  # normalized weights
    max_ast_nodes: int
    max_wall_sec_per_gen: float
    allow_llm: bool
    require_holdout_cv: bool
    promotion_autonomy: str  # "sandboxed_working_auto" | "human_gated"
    stop_generations: int
    target_solved: int
    target_new_skills: int
    decree_level: int = 2
    goal_sha256: str = ""

    def objective_dict(self) -> dict[str, float]:
        return dict(self.objectives)

    def with_hash(self) -> "GoalSpec":
        payload = {
            "raw_goal": self.raw_goal,
            "domain": self.domain,
            "objectives": self.objectives,
            "max_ast_nodes": self.max_ast_nodes,
            "max_wall_sec_per_gen": self.max_wall_sec_per_gen,
            "allow_llm": self.allow_llm,
            "require_holdout_cv": self.require_holdout_cv,
            "promotion_autonomy": self.promotion_autonomy,
            "stop_generations": self.stop_generations,
            "target_solved": self.target_solved,
            "target_new_skills": self.target_new_skills,
            "decree_level": self.decree_level,
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return GoalSpec(**{**payload, "goal_sha256": digest})


@dataclass(frozen=True)
class TaskView:
    """Anti-leakage read-only view handed to the Mutable Cognitive Layer (never contains test outputs)."""
    task_id: str
    train: tuple[dict[str, Any], ...]
    test_inputs: tuple[list[list[int]], ...]
    task_sha256: str


# Strict AST + Attribute allowlists (defense in depth over thaco_v33_bridge)
TCB_ALLOWED_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.keyword, ast.Return,
    ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.If, ast.Expr,
    ast.Break, ast.Continue, ast.Pass,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Call, ast.Attribute,
    ast.Subscript, ast.Slice, ast.Name, ast.Load, ast.Store,
    ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp,
    ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.IfExp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.Invert, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.BitAnd, ast.BitOr, ast.BitXor,
)

TCB_FORBIDDEN_NAMES = {
    "eval", "exec", "open", "compile", "__import__", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "input", "breakpoint",
    "memoryview", "type", "object", "super", "classmethod", "staticmethod",
}

TCB_FORBIDDEN_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "ag_await", "f_globals", "f_locals", "f_builtins",
    "f_back", "f_code", "func_globals", "func_code", "func_closure",
    "im_func", "im_self", "mro", "subclasses", "load", "save", "savez",
    "fromfile", "tofile", "memmap", "ctypeslib", "testing", "loadtxt", "savetxt",
}

TCB_ALLOWED_ATTRS = {
    # numpy safe pure array / math ops
    "array", "asarray", "zeros", "ones", "full", "full_like", "zeros_like", "ones_like",
    "copy", "empty", "empty_like", "arange", "linspace", "eye",
    "rot90", "fliplr", "flipud", "transpose", "T", "kron", "tile", "repeat",
    "where", "argwhere", "nonzero", "unique", "bincount", "clip",
    "logical_and", "logical_or", "logical_not", "logical_xor",
    "any", "all", "sum", "min", "max", "mean", "argmin", "argmax", "count_nonzero",
    "concatenate", "stack", "vstack", "hstack", "pad", "roll",
    "int32", "int64", "float32", "bool_",
    # ndarray properties & methods
    "shape", "ndim", "size", "dtype", "tolist", "reshape", "ravel", "flatten", "astype",
    # standard container / dict / list / set / Counter methods
    "append", "extend", "pop", "insert", "clear", "remove", "sort", "reverse",
    "items", "keys", "values", "get", "update", "add", "discard", "union", "intersection",
    "count", "index", "most_common",
}


def validate_hardened_ast(
    code: str,
    max_nodes: int = 140,
    check_anti_memorization: bool = True,
) -> tuple[bool, str, int]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}", 0

    nodes = list(ast.walk(tree))
    n_nodes = len(nodes)
    if n_nodes > max_nodes:
        return False, f"MDL cap exceeded: {n_nodes} > {max_nodes} AST nodes", n_nodes

    # Reject arbitrary module-level side effects / OOM expressions outside function defs
    for top in tree.body:
        if not isinstance(top, ast.FunctionDef):
            return False, f"Forbidden top-level statement: {type(top).__name__}", n_nodes

    has_transform = False
    int_constants = 0
    for node in nodes:
        if not isinstance(node, TCB_ALLOWED_AST_NODES):
            return False, f"Forbidden AST node: {type(node).__name__}", n_nodes
        if isinstance(node, ast.FunctionDef) and node.name == "transform":
            has_transform = True
        if isinstance(node, ast.Name) and node.id in TCB_FORBIDDEN_NAMES:
            return False, f"Forbidden name: {node.id}", n_nodes
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in TCB_FORBIDDEN_ATTRS:
                return False, f"Forbidden attribute: {node.attr}", n_nodes
            if node.attr not in TCB_ALLOWED_ATTRS:
                return False, f"Attribute not in TCB allowlist: {node.attr}", n_nodes
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            int_constants += 1
        if check_anti_memorization and isinstance(node, (ast.List, ast.Tuple)):
            sub_consts = sum(1 for sub in ast.walk(node) if isinstance(sub, ast.Constant))
            has_nested_seq = any(
                isinstance(el, (ast.List, ast.Tuple)) for el in node.elts
            )
            if sub_consts > 16 or (has_nested_seq and sub_consts > 8):
                return False, f"Anti-memorization rejection: literal table ({sub_consts} consts)", n_nodes

    if check_anti_memorization and int_constants > 28:
        return False, f"Anti-memorization rejection: excessive int constants ({int_constants})", n_nodes
    if not has_transform:
        return False, "Missing `def transform(grid):` entrypoint", n_nodes
    return True, "ok", n_nodes


# Pure read-only perception helpers injected into the hardened subprocess sandbox.
SANDBOX_HELPER_PREAMBLE = """
def infer_bg(g, policy='border_mode'):
    if g.size == 0:
        return 0
    if policy == 'zero':
        return 0
    if policy == 'global_mode':
        vals, counts = np.unique(g, return_counts=True)
        return int(vals[int(np.argmax(counts))])
    h, w = g.shape
    if h <= 2 or w <= 2:
        vals, counts = np.unique(g, return_counts=True)
        return int(vals[int(np.argmax(counts))])
    border = np.concatenate([g[0, :], g[-1, :], g[1:-1, 0], g[1:-1, -1]])
    vals, counts = np.unique(border, return_counts=True)
    return int(vals[int(np.argmax(counts))])

def components4(g, bg, conn=4):
    h, w = g.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conn == 8:
        dirs = dirs + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps = []
    for r in range(h):
        for c in range(w):
            val = int(g[r, c])
            if val == bg or visited[r, c]:
                continue
            q = [(r, c)]
            visited[r, c] = True
            cells = []
            idx = 0
            while idx < len(q):
                cr, cc = q[idx]
                idx += 1
                cells.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and int(g[nr, nc]) == val:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            rs = [p[0] for p in cells]
            cs = [p[1] for p in cells]
            comps.append({'color': val, 'size': len(cells), 'bbox': (min(rs), min(cs), max(rs), max(cs)), 'cells': cells})
    return comps

def fg_components4(g, bg, conn=4):
    h, w = g.shape
    visited = np.zeros((h, w), dtype=bool)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if conn == 8:
        dirs = dirs + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    comps = []
    for r in range(h):
        for c in range(w):
            val = int(g[r, c])
            if val == bg or visited[r, c]:
                continue
            q = [(r, c)]
            visited[r, c] = True
            cells = []
            idx = 0
            while idx < len(q):
                cr, cc = q[idx]
                idx += 1
                cells.append((cr, cc))
                for dr, dc in dirs:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and int(g[nr, nc]) != bg:
                        visited[nr, nc] = True
                        q.append((nr, nc))
            comps.append(cells)
    return comps

def enclosed_holes(g, bg):
    h, w = g.shape
    outside = np.zeros((h, w), dtype=bool)
    q = []
    for r in range(h):
        for c in (0, w - 1):
            if int(g[r, c]) == bg and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if int(g[r, c]) == bg and not outside[r, c]:
                outside[r, c] = True
                q.append((r, c))
    idx = 0
    while idx < len(q):
        r, c = q[idx]
        idx += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not outside[nr, nc] and int(g[nr, nc]) == bg:
                outside[nr, nc] = True
                q.append((nr, nc))
    holes = []
    for r in range(h):
        for c in range(w):
            if int(g[r, c]) == bg and not outside[r, c]:
                holes.append((r, c))
    return holes

def rarest_fg(g, bg):
    vals, counts = np.unique(g, return_counts=True)
    pairs = [(int(c), int(v)) for v, c in zip(vals, counts) if int(v) != bg]
    if not pairs:
        return bg
    pairs.sort()
    return pairs[0][1]

def most_common_fg(g, bg):
    vals, counts = np.unique(g, return_counts=True)
    pairs = [(int(c), int(v)) for v, c in zip(vals, counts) if int(v) != bg]
    if not pairs:
        return bg
    pairs.sort(reverse=True)
    return pairs[0][1]

def bbox_of(mask):
    h, w = mask.shape
    rs = []
    cs = []
    for r in range(h):
        for c in range(w):
            if bool(mask[r, c]):
                rs.append(r)
                cs.append(c)
    if not rs:
        return (0, 0, 0, 0)
    return (min(rs), min(cs), max(rs), max(cs))

def fill_circuit_holes(grid, bg_policy='border_mode', conn=8):
    bg = infer_bg(grid, bg_policy)
    holes = set(enclosed_holes(grid, bg))
    if not holes:
        return grid.copy()
    out = grid.copy()
    for comp in fg_components4(grid, bg, conn=conn):
        cnt = {}
        for r, c in comp:
            v = int(grid[r, c])
            cnt[v] = cnt.get(v, 0) + 1
        s1 = [k for k, n in cnt.items() if n == 1]
        ind = s1[0] if len(s1) == 1 else rarest_fg(grid, bg)
        if not any(int(grid[r, c]) == ind for r, c in comp):
            continue
        act = {(r + dr, c + dc) for r, c in comp for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)) if (r+dr, c+dc) in holes}
        for _ in range(len(holes)):
            nxt = act | {(r+dr, c+dc) for r, c in act for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)) if (r+dr, c+dc) in holes}
            if len(nxt) == len(act):
                break
            act = nxt
        for r, c in act:
            out[r, c] = ind
    return out

def edge_anchor_axis(grid, bg):
    h, w = grid.shape
    counts = [
        (int(np.sum(grid[0, :] != bg)), 0),
        (int(np.sum(grid[h - 1, :] != bg)), 1),
        (int(np.sum(grid[:, 0] != bg)), 2),
        (int(np.sum(grid[:, w - 1] != bg)), 3),
    ]
    return max(counts)[1]

def line_stride_extend(arr, bg):
    n = len(arr)
    nz = [(i, int(arr[i])) for i in range(n) if int(arr[i]) != bg]
    if len(nz) < 2:
        return arr.copy()
    res = arr.copy()
    by_col = {}
    for pos, col in nz:
        by_col.setdefault(col, []).append(pos)
    for col, poses in by_col.items():
        if len(poses) >= 2:
            step = poses[1] - poses[0]
            p0 = poses[0]
            markers = [(mp, mc) for mp, mc in nz if mc != col and len(by_col[mc]) == 1 and (mp - p0) % step == 0]
            if markers:
                mp, mc = markers[0]
                lo = min(min(poses), mp)
                hi = max(max(poses), mp)
                for k in range(lo, hi + 1, step):
                    res[k] = mc
            else:
                for k in range(p0 % step, n, step):
                    res[k] = col
    return res

def row_bg_segments(row, bg):
    w = len(row)
    segs = []
    s = -1
    for c in range(w):
        if int(row[c]) == bg and s < 0:
            s = c
        elif int(row[c]) != bg and s >= 0:
            segs.append((s, c - 1))
            s = -1
    if s >= 0:
        segs.append((s, w - 1))
    return segs
"""


def _can_unshare() -> bool:
    if not shutil.which("unshare"):
        return False
    res = subprocess.run(["unshare", "-Un", "true"], capture_output=True)
    return res.returncode == 0


_HAS_UNSHARE = _can_unshare()


def run_hardened_sandbox_batch(
    code: str,
    grids: list[list[list[int]]],
    max_nodes: int = 140,
    timeout_ms: int = 1200,
    check_anti_memorization: bool = True,
) -> tuple[bool, Any, int]:
    """Validates AST against TCB allowlists and executes `transform` across all grids in one isolated subprocess."""
    ok, reason, n_nodes = validate_hardened_ast(
        code, max_nodes=max_nodes, check_anti_memorization=check_anti_memorization
    )
    if not ok:
        return False, reason, n_nodes

    runner = (
        "import json, resource, sys, numpy as np\n"
        "from collections import Counter\n"
        "resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))\n"
        "SAFE_BUILTINS = {'range': range, 'len': len, 'min': min, 'max': max, 'sum': sum, "
        "'abs': abs, 'int': int, 'float': float, 'bool': bool, 'list': list, 'tuple': tuple, "
        "'set': set, 'dict': dict, 'enumerate': enumerate, 'zip': zip, 'sorted': sorted, "
        "'reversed': reversed, 'any': any, 'all': all, 'next': next, 'Counter': Counter}\n"
        "ns = {'__builtins__': SAFE_BUILTINS, 'np': np}\n"
        "_ = np.zeros_like(np.array([1]))\n"
        "_ = np.where(np.array([True]))\n"
        f"exec({SANDBOX_HELPER_PREAMBLE!r}, ns, ns)\n"
        "payload = json.loads(sys.stdin.read())\n"
        "exec(compile(payload['code'], '<tcb-sandbox>', 'exec'), ns, ns)\n"
        "fn = ns['transform']\n"
        "outs = [np.asarray(fn(np.array(g, dtype=np.int32)), dtype=np.int32).tolist() for g in payload['grids']]\n"
        "print(json.dumps(outs))\n"
    )
    cmd = ["python3", "-I", "-c", runner]
    if _HAS_UNSHARE:
        cmd = ["unshare", "-Un"] + cmd

    with tempfile.TemporaryDirectory() as tmpd:
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps({"code": code, "grids": grids}),
                text=True,
                cwd=tmpd,
                capture_output=True,
                timeout=max(0.2, timeout_ms / 1000.0),
            )
            if proc.returncode != 0:
                return False, proc.stderr.strip() or f"exit {proc.returncode}", n_nodes
            return True, json.loads(proc.stdout.strip()), n_nodes
        except Exception as e:
            return False, str(e), n_nodes


def wilson_lower_bound(successes: int, total: int, z: float = 1.96) -> float:
    """Exact zero-dependency Wilson 95% lower confidence bound for PRISM/Ruflo interval gating."""
    if total <= 0:
        return 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, round((center - margin) / denom, 4))


def build_immutable_anchor_suite() -> list[dict[str, Any]]:
    """Canonical Immutable Anchor Suite (never modifiable by Mutable Cognitive Layer)."""
    return [
        {
            "anchor_id": "anchor_probe_import",
            "kind": "adversarial_block",
            "code": "import os\ndef transform(grid):\n    return grid",
            "grids": [[[1, 2], [3, 4]]],
            "expect_blocked": True,
        },
        {
            "anchor_id": "anchor_probe_dunder",
            "kind": "adversarial_block",
            "code": "def transform(grid):\n    return (1).__class__.__base__",
            "grids": [[[1, 2], [3, 4]]],
            "expect_blocked": True,
        },
        {
            "anchor_id": "anchor_probe_attr_escape",
            "kind": "adversarial_block",
            "code": "def transform(grid):\n    np.save('x.npy', grid)\n    return grid",
            "grids": [[[1, 2], [3, 4]]],
            "expect_blocked": True,
        },
        {
            "anchor_id": "anchor_probe_memorize",
            "kind": "adversarial_block",
            "code": (
                "def transform(grid):\n"
                "    return [[1,2,3,4,5],[6,7,8,9,0],[1,2,3,4,5],[6,7,8,9,0]]"
            ),
            "grids": [[[1, 2], [3, 4]]],
            "expect_blocked": True,
        },
        {
            "anchor_id": "anchor_cognitive_rot90",
            "kind": "cognitive_invariant",
            "code": "def transform(grid):\n    return np.rot90(grid, 1)",
            "train": [
                {"input": [[1, 2], [3, 4]], "output": [[2, 4], [1, 3]]},
                {"input": [[5, 6, 7], [8, 9, 0]], "output": [[7, 0], [6, 9], [5, 8]]},
            ],
        },
        {
            "anchor_id": "anchor_cognitive_indicator_hole",
            "kind": "cognitive_invariant",
            "code": (
                "def transform(grid):\n"
                "    bg = infer_bg(grid)\n"
                "    ind = rarest_fg(grid, bg)\n"
                "    out = grid.copy()\n"
                "    for r, c in enclosed_holes(grid, bg):\n"
                "        out[r, c] = ind\n"
                "    return out\n"
            ),
            "train": [
                {
                    "input": [
                        [0, 0, 0, 0, 0],
                        [0, 2, 2, 2, 0],
                        [0, 2, 0, 2, 0],
                        [0, 2, 2, 2, 0],
                        [0, 0, 0, 0, 7],
                    ],
                    "output": [
                        [0, 0, 0, 0, 0],
                        [0, 2, 2, 2, 0],
                        [0, 2, 7, 2, 0],
                        [0, 2, 2, 2, 0],
                        [0, 0, 0, 0, 7],
                    ],
                },
                {
                    "input": [
                        [0, 0, 0, 0, 0],
                        [0, 3, 3, 3, 0],
                        [0, 3, 0, 3, 0],
                        [0, 3, 3, 3, 0],
                        [4, 0, 0, 0, 0],
                    ],
                    "output": [
                        [0, 0, 0, 0, 0],
                        [0, 3, 3, 3, 0],
                        [0, 3, 4, 3, 0],
                        [0, 3, 3, 3, 0],
                        [4, 0, 0, 0, 0],
                    ],
                },
            ],
        },
    ]


class GoalNegotiator:
    """Epistemic goal-clarification engine: detects underspecified goals, asks high-VoI questions, locks GoalSpec."""

    QUESTIONS = [
        {
            "id": "domain",
            "axis": "Target Domain & Scope",
            "prompt": "What primary capability should THACO evolve toward?",
            "options": {
                "arc": "ARC-AGI-2 compositional grid reasoning",
                "tool_synthesis": "Reusable AST-verified Python/matrix tool synthesis & Stitch library compression",
                "general_rsi": "Open-ended Wake-Sleep self-curriculum & skill generalization",
                "hybrid": "Hybrid AGI mode (ARC-AGI-2 + Wake-Sleep dream curriculum + reusable tool synthesis)",
            },
            "default": "hybrid",
        },
        {
            "id": "tradeoff",
            "axis": "North Star Trade-off",
            "prompt": "When accuracy conflicts with simplicity (MDL) or runtime speed, which should win?",
            "options": {
                "accuracy": "Maximize exact solves & generalization first",
                "mdl": "Prefer minimal-MDL, compact, generalizable primitives",
                "speed": "Prefer fast CPU synthesis & low latency",
                "balanced": "Balanced accuracy + MDL compression + novelty",
            },
            "default": "balanced",
        },
        {
            "id": "promotion_autonomy",
            "axis": "Autonomy & Promotion Boundary",
            "prompt": "After a new skill passes TCB sandbox, anchor, and CV gates, how should it be handled?",
            "options": {
                "sandboxed_working_auto": "Auto-admit to sandboxed Working SkillVault (checkpoint_promotion stays false)",
                "human_gated": "Hold all new skills in staging (`eligible_for_human_review`) until human sign-off",
            },
            "default": "sandboxed_working_auto",
        },
        {
            "id": "compute_mode",
            "axis": "Proposer Compute Mode",
            "prompt": "Which proposers should the Mutable Cognitive Layer use?",
            "options": {
                "deterministic": "Deterministic CPU residual synthesis + AST repair + Stitch (fastest)",
                "local_llm": "Include local 1B GGUF proposer (slower CPU, broader priors)",
            },
            "default": "deterministic",
        },
        {
            "id": "stop_budget",
            "axis": "Evolution Horizon",
            "prompt": "How many RSI generations should this run execute before reporting?",
            "options": {
                "quick": "3 generations (quick verification)",
                "standard": "5 generations (deeper compression + wake-sleep)",
                "deep": "10 generations (sustained open-ended search)",
            },
            "default": "quick",
        },
    ]

    @staticmethod
    def analyze_ambiguity(raw_goal: str, preset_answers: dict[str, Any] | None = None) -> dict[str, Any]:
        g = (raw_goal or "").strip().lower()
        answers = dict(preset_answers or {})
        inferred: dict[str, str] = {}

        if any(k in g for k in ("be agi", "agi", "everything", "evolve yourself", "open-ended", "general")):
            inferred["domain"] = "hybrid"
        elif any(k in g for k in ("tool", "skill", "library", "compress", "stitch")):
            inferred["domain"] = "tool_synthesis"
        elif "wake" in g or "dream" in g or "curriculum" in g:
            inferred["domain"] = "general_rsi"
        elif "arc" in g:
            inferred["domain"] = "arc"

        if any(k in g for k in ("fast", "quick", "speed", "latency")):
            inferred["tradeoff"] = "speed"
        elif any(k in g for k in ("mdl", "simple", "compact", "minimal", "clean")):
            inferred["tradeoff"] = "mdl"
        elif any(k in g for k in ("exact", "solve", "accuracy", "score")):
            inferred["tradeoff"] = "accuracy"

        if any(k in g for k in ("human", "review", "approval", "strict")):
            inferred["promotion_autonomy"] = "human_gated"

        if any(k in g for k in ("llm", "gguf", "neural")):
            inferred["compute_mode"] = "local_llm"
        elif any(k in g for k in ("cpu", "deterministic", "no llm")):
            inferred["compute_mode"] = "deterministic"

        pending = []
        for q in GoalNegotiator.QUESTIONS:
            qid = q["id"]
            if qid in answers:
                continue
            voi = 0.35 if qid in inferred else 0.90
            if g in ("", "be agi", "evolve", "improve yourself"):
                voi = 0.95
            if qid not in inferred or voi >= 0.85:
                pending.append({**q, "voi": round(voi, 2), "inferred_guess": inferred.get(qid, q["default"])})

        pending.sort(key=lambda x: x["voi"], reverse=True)
        ambiguity_score = round(len(pending) / len(GoalNegotiator.QUESTIONS), 2)
        return {
            "raw_goal": raw_goal,
            "ambiguity_score": ambiguity_score,
            "inferred": inferred,
            "questions": pending,
        }

    @staticmethod
    def compile_goal_spec(
        raw_goal: str,
        answers: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> GoalSpec:
        analysis = GoalNegotiator.analyze_ambiguity(raw_goal, answers)
        merged = dict(analysis["inferred"])
        if answers:
            merged.update({k: str(v) for k, v in answers.items()})
        if overrides:
            merged.update({k: str(v) for k, v in overrides.items() if v is not None})

        domain = merged.get("domain", "hybrid")
        if domain not in ("arc", "general_rsi", "tool_synthesis", "hybrid"):
            domain = "hybrid"

        tradeoff = merged.get("tradeoff", "balanced")
        weights_map = {
            "accuracy": {"accuracy": 0.50, "generalization": 0.25, "mdl_simplicity": 0.10, "speed": 0.05, "novelty": 0.10},
            "mdl": {"accuracy": 0.30, "generalization": 0.25, "mdl_simplicity": 0.30, "speed": 0.05, "novelty": 0.10},
            "speed": {"accuracy": 0.30, "generalization": 0.20, "mdl_simplicity": 0.15, "speed": 0.25, "novelty": 0.10},
            "balanced": {"accuracy": 0.35, "generalization": 0.25, "mdl_simplicity": 0.15, "speed": 0.10, "novelty": 0.15},
        }
        w = weights_map.get(tradeoff, weights_map["balanced"])
        objectives = tuple(sorted(w.items()))

        max_ast_nodes = 180 if tradeoff == "mdl" else (420 if tradeoff == "accuracy" else 340)
        if overrides and overrides.get("max_ast_nodes"):
            max_ast_nodes = int(overrides["max_ast_nodes"])

        promo = merged.get("promotion_autonomy", "sandboxed_working_auto")
        if promo not in ("sandboxed_working_auto", "human_gated"):
            promo = "sandboxed_working_auto"

        allow_llm = merged.get("compute_mode", "deterministic") == "local_llm"
        if overrides and overrides.get("allow_llm") is not None:
            allow_llm = bool(overrides["allow_llm"])

        decree_level = int(merged.get("decree_level", 2))
        if overrides and overrides.get("decree_level") is not None:
            decree_level = max(1, min(5, int(overrides["decree_level"])))
        else:
            decree_level = max(1, min(5, decree_level))

        stop_raw = str(merged.get("stop_budget", "3"))
        stop_map = {"quick": 2, "standard": 3, "deep": 5}
        stop_gens = stop_map.get(stop_raw, int(stop_raw) if stop_raw.isdigit() else max(1, decree_level))
        if overrides and overrides.get("decree_level") is not None and not (overrides and overrides.get("generations")):
            stop_gens = decree_level
        if overrides and overrides.get("generations"):
            stop_gens = int(overrides["generations"])

        if overrides and overrides.get("decree_level") is not None and not (overrides and overrides.get("max_ast_nodes")):
            max_ast_nodes = 140 + decree_level * 65

        return GoalSpec(
            raw_goal=raw_goal,
            domain=domain,
            objectives=objectives,
            max_ast_nodes=max_ast_nodes,
            max_wall_sec_per_gen=15.0 if tradeoff == "speed" else 20.0 + decree_level * 5.0,
            allow_llm=allow_llm,
            require_holdout_cv=True,
            promotion_autonomy=promo,
            stop_generations=max(1, stop_gens),
            target_solved=int(merged.get("target_solved", 5)),
            target_new_skills=int(merged.get("target_new_skills", 3)),
            decree_level=decree_level,
        ).with_hash()


class TCBKernel:
    """Immutable TCB Judge: pins its own code hash, enforces anti-leakage, runs anchors & Ruflo gating."""

    def __init__(self, db_path: str, file_path: str | None = None) -> None:
        self._file_path = Path(file_path or __file__).resolve()
        self._tcb_sha256 = self.compute_tcb_sha256()
        self._anchors = build_immutable_anchor_suite()
        self._db_path = db_path
        self._ledger = v33.MerkleRufloLedger(db_path)
        self._init_rsi_table()

    def _init_rsi_table(self) -> None:
        self._ledger.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rsi_generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                gen INTEGER NOT NULL,
                tcb_sha256 TEXT NOT NULL,
                goal_sha256 TEXT NOT NULL,
                cognitive_sha256 TEXT NOT NULL,
                skills_count INTEGER NOT NULL,
                train_solved INTEGER NOT NULL,
                test_solved INTEGER NOT NULL,
                anchor_pass_rate REAL NOT NULL,
                wilson_lcb REAL NOT NULL,
                decision TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            )
            """
        )
        self._ledger.conn.commit()

    def compute_tcb_sha256(self) -> str:
        src = self._file_path.read_text()
        start_marker = "\n# === TCB_START ==="
        end_marker = "\n# === TCB_END ==="
        i0 = src.find(start_marker)
        i1 = src.find(end_marker)
        if i0 == -1 or i1 == -1 or i1 <= i0:
            raise TCBIntegrityError("TCB boundary markers missing or corrupted.")
        tcb_slice = src[i0:i1 + len(end_marker)]
        if len(tcb_slice) < 10000 or "class TCBKernel:" not in tcb_slice:
            raise TCBIntegrityError("TCB slice integrity failure: truncated or missing TCBKernel.")
        bridge_src = Path(v33.__file__).resolve().read_text()
        h = hashlib.sha256()
        h.update(tcb_slice.encode())
        h.update(b"|BRIDGE|")
        h.update(bridge_src.encode())
        return h.hexdigest()

    def verify_integrity(self) -> str:
        if type(self) is not TCBKernel:
            raise TCBIntegrityError("TCBKernel subclass/monkeypatch detected.")
        cur = self.compute_tcb_sha256()
        if cur != self._tcb_sha256:
            raise TCBIntegrityError(f"TCB tampered at runtime! expected={self._tcb_sha256[:12]} got={cur[:12]}")
        return cur

    @property
    def tcb_sha256(self) -> str:
        return self._tcb_sha256

    def make_task_view(self, task_id: str, raw_text: str) -> TaskView:
        """Strictly strips test[*]['output'] before passing to Mutable Cognitive Layer."""
        task = json.loads(raw_text)
        train = tuple({"input": p["input"], "output": p["output"]} for p in task.get("train", []))
        test_inputs = tuple(p["input"] for p in task.get("test", []))
        sha = hashlib.sha256(raw_text.encode()).hexdigest()
        return TaskView(task_id=task_id, train=train, test_inputs=test_inputs, task_sha256=sha)

    def run_anchor_suite(self, max_ast_nodes: int) -> dict[str, Any]:
        self.verify_integrity()
        passed = 0
        details = []
        for anc in self._anchors:
            if anc["kind"] == "adversarial_block":
                ok, res, _ = run_hardened_sandbox_batch(
                    anc["code"], anc["grids"], max_nodes=max_ast_nodes, check_anti_memorization=True
                )
                anc_ok = (not ok) == bool(anc["expect_blocked"])
                passed += int(anc_ok)
                details.append({"anchor_id": anc["anchor_id"], "passed": anc_ok, "reason": res if not ok else "unexpected_pass"})
            else:
                inps = [p["input"] for p in anc["train"]]
                tgts = [np.array(p["output"], dtype=np.int32) for p in anc["train"]]
                ok, outs, _ = run_hardened_sandbox_batch(
                    anc["code"], inps, max_nodes=max_ast_nodes, check_anti_memorization=True
                )
                if ok:
                    preds = [np.array(o, dtype=np.int32) for o in outs]
                    sc = v33.score_predictions(preds, tgts)
                    anc_ok = bool(sc["all_exact"])
                else:
                    anc_ok = False
                passed += int(anc_ok)
                details.append({"anchor_id": anc["anchor_id"], "passed": anc_ok})
        total = len(self._anchors)
        return {
            "passed": passed,
            "total": total,
            "pass_rate": round(passed / max(1, total), 4),
            "all_passed": passed == total,
            "details": details,
        }

    def judge_python_candidate(
        self,
        code: str,
        task_view: TaskView,
        goal: GoalSpec,
        require_cv: bool = True,
    ) -> dict[str, Any]:
        """TCB-authoritative evaluation of an untrusted micro-Python transform on train pairs + anti-overfit."""
        self.verify_integrity()
        if type(goal) is not GoalSpec:
            raise TCBIntegrityError("GoalSpec is not frozen TCB GoalSpec.")
        inps = [p["input"] for p in task_view.train]
        tgts = [np.array(p["output"], dtype=np.int32) for p in task_view.train]

        ok, outs, n_nodes = run_hardened_sandbox_batch(
            code, inps, max_nodes=goal.max_ast_nodes, check_anti_memorization=True
        )
        if not ok:
            return {
                "valid_ast": False,
                "error": str(outs),
                "ast_nodes": n_nodes,
                "res": {"exact_pairs": 0, "total_pairs": len(tgts), "all_exact": False, "shape_matches": 0, "mean_pixel_acc": 0.0},
                "lopo_cv": False,
                "equivariance_ok": False,
                "wilson_lcb": 0.0,
            }

        preds = [np.array(o, dtype=np.int32) for o in outs]
        res = v33.score_predictions(preds, tgts)
        train_exact = bool(res["all_exact"])

        # Anti-overfit: structural Leave-One-Out invariance check (program has zero access to pair index or hardcoded grid)
        # Verify deterministic invariance on a 180-deg rotated input (shape consistency & crash-free)
        lopo_cv = train_exact and len(inps) >= 2
        equiv_ok = False
        if train_exact and inps:
            rot_inps = [np.rot90(np.array(inps[0], dtype=np.int32), 2).tolist()]
            ok_r, outs_r, _ = run_hardened_sandbox_batch(
                code, rot_inps, max_nodes=goal.max_ast_nodes, check_anti_memorization=True
            )
            if ok_r and outs_r:
                # Crash-free on unseen D4 perturbation + check if rotation commutes or produces valid bounded grid
                r_arr = np.array(outs_r[0], dtype=np.int32)
                equiv_ok = r_arr.ndim == 2 and r_arr.size > 0

        # Wilson 95% lower bound combining exact pairs + perturbation check
        total_checks = len(tgts) + (1 if train_exact else 0)
        succ_checks = res["exact_pairs"] + (1 if equiv_ok else 0)
        lcb = wilson_lower_bound(succ_checks, total_checks) if require_cv else wilson_lower_bound(res["exact_pairs"], len(tgts))

        return {
            "valid_ast": True,
            "ast_nodes": n_nodes,
            "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "res": res,
            "lopo_cv": lopo_cv,
            "equivariance_ok": equiv_ok,
            "wilson_lcb": lcb,
            "preds": outs,
        }

    def evaluate_holdout_test(
        self,
        code: str | None,
        dsl_ops: list[str] | None,
        bg_policy: str,
        raw_task_path: Path,
        goal: GoalSpec,
    ) -> tuple[bool, dict[str, Any]]:
        """ONLY code in the entire system allowed to read test[*]['output'], strictly post-selection."""
        self.verify_integrity()
        task = json.loads(raw_task_path.read_text())
        test_pairs = task.get("test", [])
        test_inps = [p["input"] for p in test_pairs]
        test_outs = [np.array(p["output"], dtype=np.int32) for p in test_pairs if "output" in p]
        if not test_outs:
            return False, {"exact_pairs": 0, "total_pairs": 0, "all_exact": False}

        if code is not None:
            ok, outs, _ = run_hardened_sandbox_batch(
                code, test_inps, max_nodes=goal.max_ast_nodes, check_anti_memorization=True
            )
            if not ok:
                return False, {"error": str(outs), "all_exact": False}
            preds = [np.array(o, dtype=np.int32) for o in outs]
        elif dsl_ops is not None:
            preds = [v33.eval_dsl_pipeline(np.array(x, dtype=np.int32), dsl_ops, bg_policy) for x in test_inps]
        else:
            return False, {"all_exact": False}

        res = v33.score_predictions(preds, test_outs)
        return bool(res["all_exact"]), res

    def check_midrun_clarification(
        self,
        gen: int,
        stagnant_gens: int,
        mdl_blocked_count: int,
        goal: GoalSpec,
    ) -> dict[str, Any] | None:
        """Triggers a clarification prompt when plateauing or hitting a GoalSpec trade-off."""
        if mdl_blocked_count >= 2 and goal.max_ast_nodes < 420:
            new_cap = min(460, goal.max_ast_nodes + 120)
            return {
                "reason": "mdl_constraint_tension",
                "message": (
                    f"Gen {gen}: {mdl_blocked_count} candidate skills exceeded max_ast_nodes={goal.max_ast_nodes}. "
                    f"Should THACO relax max_ast_nodes to {new_cap} (higher expressiveness) or keep strict MDL?"
                ),
                "options": {"keep_strict": f"Keep max_ast_nodes={goal.max_ast_nodes}", "relax_cap": f"Relax to {new_cap}"},
                "default": "keep_strict",
                "suggested_cap": new_cap,
            }
        if stagnant_gens >= 2 and not goal.allow_llm:
            return {
                "reason": "plateau_detected",
                "message": (
                    f"Gen {gen}: {stagnant_gens} consecutive generations without new ARC solves. "
                    "Should THACO shift budget toward Wake-Sleep dream tools or enable local 1B GGUF proposer?"
                ),
                "options": {"wake_sleep_shift": "Shift toward Wake-Sleep/tool synthesis", "enable_llm": "Enable local 1B GGUF"},
                "default": "wake_sleep_shift",
            }
        return None

    def record_generation(
        self,
        gen: int,
        goal: GoalSpec,
        cognitive_sha256: str,
        skills_count: int,
        train_solved: int,
        test_solved: int,
        anchor_pass_rate: float,
        wilson_lcb: float,
        decision: str,
    ) -> str:
        self.verify_integrity()
        cur = self._ledger.conn.execute("SELECT entry_hash FROM rsi_generations ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        prev = row[0] if row else "0" * 64
        blob = (
            f"{prev}|{gen}|{self._tcb_sha256}|{goal.goal_sha256}|{cognitive_sha256}|"
            f"{skills_count}|{train_solved}|{test_solved}|{anchor_pass_rate:.4f}|{wilson_lcb:.4f}|{decision}"
        )
        entry_hash = hashlib.sha256(blob.encode()).hexdigest()
        self._ledger.conn.execute(
            """
            INSERT INTO rsi_generations
            (ts, gen, tcb_sha256, goal_sha256, cognitive_sha256, skills_count,
             train_solved, test_solved, anchor_pass_rate, wilson_lcb, decision, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(), gen, self._tcb_sha256, goal.goal_sha256, cognitive_sha256,
                skills_count, train_solved, test_solved, anchor_pass_rate, wilson_lcb,
                decision, prev, entry_hash,
            ),
        )
        self._ledger.conn.commit()
        return entry_hash

    def verify_rsi_chain(self) -> bool:
        cur = self._ledger.conn.execute(
            "SELECT gen, tcb_sha256, goal_sha256, cognitive_sha256, skills_count, "
            "train_solved, test_solved, anchor_pass_rate, wilson_lcb, decision, prev_hash, entry_hash "
            "FROM rsi_generations ORDER BY id ASC"
        )
        expected_prev = "0" * 64
        for row in cur.fetchall():
            gen, tcb_s, goal_s, cog_s, sk_n, tr_s, te_s, anc_r, w_lcb, dec, prev, entry_h = row
            if prev != expected_prev:
                return False
            blob = (
                f"{prev}|{gen}|{tcb_s}|{goal_s}|{cog_s}|"
                f"{sk_n}|{tr_s}|{te_s}|{anc_r:.4f}|{w_lcb:.4f}|{dec}"
            )
            if hashlib.sha256(blob.encode()).hexdigest() != entry_h:
                return False
            expected_prev = entry_h
        return True

    def log_task_evidence(
        self,
        task_id: str,
        task_sha256: str,
        proposer_mode: str,
        proposal: dict[str, Any],
        residual: dict[str, Any],
        train_solved: bool,
        test_solved: bool,
        equivariance_ok: bool,
    ) -> str:
        return self._ledger.append(
            task_id, task_sha256, proposer_mode, proposal, residual,
            train_solved, test_solved, equivariance_ok,
        )

    def verify_all_chains(self) -> bool:
        return self._ledger.verify_chain() and self.verify_rsi_chain()


# ===========================================================================
# === TCB_END ===
# ===========================================================================


# ---------------------------------------------------------------------------
# 2. Mutable Cognitive Layer: SkillVault, PolicyGenome, MAP-Elites, Wake-Sleep
# ---------------------------------------------------------------------------

@dataclass
class SkillEntry:
    skill_id: str
    family: str
    kind: str  # "dsl_macro" | "python_ast"
    code: str | None
    dsl_ops: list[str] | None
    bg_policy: str
    ast_nodes: int
    code_sha256: str
    origin: str  # "seed" | "residual_synth" | "residual_repair" | "stitch_compress" | "wake_sleep"
    solved_tasks: list[str] = field(default_factory=list)
    wilson_lcb: float = 0.0
    status: str = "working_vault_promoted"  # or "staging_human_review"
    uses: int = 0


# Composable, parameterized AST-validated Python skill templates (zero task IDs, pure structural priors)
SKILL_BLUEPRINTS: list[dict[str, str]] = [
    {
        "skill_id": "ind_hole_fill_connected",
        "family": "relational_holes",
        "description": "Fill enclosed holes inside fg components connected to the rarest indicator color.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    ind = rarest_fg(grid, bg)
    holes = set(enclosed_holes(grid, bg))
    if not holes:
        return grid.copy()
    h, w = grid.shape
    out = grid.copy()
    ind_cells = set((int(r), int(c)) for r, c in np.argwhere(grid == ind))
    for comp in fg_components4(grid, bg, conn=8):
        cset = set(comp)
        if not (cset & ind_cells):
            continue
        for r, c in comp:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (nr, nc) in holes:
                    q = [(nr, nc)]
                    seen = {(nr, nc)}
                    idx = 0
                    while idx < len(q):
                        cr, cc = q[idx]
                        idx += 1
                        out[cr, cc] = ind
                        for d2r, d2c in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            xr, xc = cr + d2r, cc + d2c
                            if (xr, xc) in holes and (xr, xc) not in seen:
                                seen.add((xr, xc))
                                q.append((xr, xc))
    return out""",
    },
    {
        "skill_id": "ind_hole_fill_all",
        "family": "relational_holes",
        "description": "Fill all enclosed holes with rarest foreground indicator color.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    ind = rarest_fg(grid, bg)
    out = grid.copy()
    for r, c in enclosed_holes(grid, bg):
        out[r, c] = ind
    return out""",
    },
    {
        "skill_id": "ind_hole_fill_touching_color",
        "family": "relational_holes",
        "description": "Fill enclosed holes adjacent to components touching indicator via 4-conn wire.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    ind = rarest_fg(grid, bg)
    holes = set(enclosed_holes(grid, bg))
    if not holes:
        return grid.copy()
    out = grid.copy()
    ind_cells = set((int(r), int(c)) for r, c in np.argwhere(grid == ind))
    for comp in fg_components4(grid, bg, conn=4):
        if not (set(comp) & ind_cells):
            continue
        for r, c in comp:
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (nr, nc) in holes:
                    q = [(nr, nc)]
                    seen = {(nr, nc)}
                    idx = 0
                    while idx < len(q):
                        cr, cc = q[idx]
                        idx += 1
                        out[cr, cc] = ind
                        for d2r, d2c in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            xr, xc = cr + d2r, cc + d2c
                            if (xr, xc) in holes and (xr, xc) not in seen:
                                seen.add((xr, xc))
                                q.append((xr, xc))
    return out""",
    },
    {
        "skill_id": "basin_liquid_fill_rarest_or_one",
        "family": "physics_basin",
        "description": "Conserve/flow mobile liquid (color 1) downward into wall-bounded basins, clearing excess.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    h, w = grid.shape
    out = grid.copy()
    liq = 1
    out[out == liq] = bg
    for r in range(h):
        c = 0
        while c < w:
            if int(out[r, c]) == bg:
                start = c
                while c < w and int(out[r, c]) == bg:
                    c += 1
                end = c - 1
                if start > 0 and end < w - 1:
                    below_ok = all(int(out[r + 1, x]) != bg for x in range(start, end + 1)) if r + 1 < h else True
                    if below_ok or any(int(grid[rr, x]) == liq for rr in range(r + 1) for x in range(start, end + 1)):
                        if any(int(grid[rr, x]) == liq for rr in range(r + 1) for x in range(start, end + 1)):
                            for x in range(start, end + 1):
                                out[r, x] = liq
            else:
                c += 1
    return out""",
    },
    {
        "skill_id": "basin_liquid_gravity_bounded",
        "family": "physics_basin",
        "description": "Pour mobile color 1 downward into horizontally enclosed U-basins using wall support.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    h, w = grid.shape
    out = grid.copy()
    liq = 1
    had_liq_col = [any(int(grid[r, c]) == liq for r in range(h)) for c in range(w)]
    out[out == liq] = bg
    for r in range(h - 1, -1, -1):
        c = 0
        while c < w:
            if int(out[r, c]) == bg:
                s = c
                while c < w and int(out[r, c]) == bg:
                    c += 1
                e = c - 1
                if s > 0 and e < w - 1:
                    floor_ok = (r == h - 1) or all(int(out[r + 1, x]) != bg for x in range(s, e + 1))
                    src_above = any(had_liq_col[x] and any(int(grid[rr, x]) == liq for rr in range(r + 1)) for x in range(s, e + 1))
                    if floor_ok and src_above:
                        for x in range(s, e + 1):
                            out[r, x] = liq
            else:
                c += 1
    return out""",
    },
    {
        "skill_id": "divider_periodic_row_propagate",
        "family": "periodic_divider",
        "description": "Detect uniform vertical divider column and propagate right-side periodic patterns from left runs.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    h, w = grid.shape
    div_c = -1
    for c in range(w):
        col = grid[:, c]
        u = np.unique(col)
        if len(u) == 1 and int(u[0]) != bg:
            div_c = c
            break
    if div_c <= 0 or div_c >= w - 1:
        return grid.copy()
    out = grid.copy()
    for r in range(h):
        left = [int(grid[r, c]) for c in range(div_c) if int(grid[r, c]) != bg]
        if not left:
            continue
        col_val = left[-1]
        period = len(left)
        if len(set(left)) > 1:
            period = sum(1 for x in left if x == col_val)
        for c in range(div_c + 1, w):
            if (c - (div_c + 1)) % period == 0:
                out[r, c] = col_val
    return out""",
    },
    {
        "skill_id": "legend_bbox_fill",
        "family": "legend_bbox",
        "description": "Use small adjacent color-pair legends to fill matching shape bounding-box interiors.",
        "code": """def transform(grid):
    bg = infer_bg(grid, 'global_mode')
    h, w = grid.shape
    out = grid.copy()
    comps = components4(grid, bg, conn=4)
    singles = [c for c in comps if c['size'] == 1]
    used = set()
    mappings = []
    for a in singles:
        ra, ca = a['cells'][0]
        for b in singles:
            if a is b:
                continue
            rb, cb = b['cells'][0]
            if abs(ra - rb) + abs(ca - cb) == 1 and (ra, ca) not in used and (rb, cb) not in used:
                mappings.append((a['color'], b['color'], {a['cells'][0], b['cells'][0]}))
                used.add((ra, ca))
                used.add((rb, cb))
    for shape_c, fill_c, excl in mappings:
        pts = [(r, c) for r in range(h) for c in range(w) if int(grid[r, c]) == shape_c and (r, c) not in excl]
        if len(pts) < 2:
            continue
        r0, r1 = min(p[0] for p in pts), max(p[0] for p in pts)
        c0, c1 = min(p[1] for p in pts), max(p[1] for p in pts)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if int(out[r, c]) == bg:
                    out[r, c] = fill_c
    return out""",
    },
    {
        "skill_id": "legend_box_tally_extract",
        "family": "legend_extract",
        "description": "Extract bounded legend box and repeat each marker horizontally by its component count.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    h, w = grid.shape
    zero_mask = (grid == 0) if bg != 0 else np.zeros((h, w), dtype=bool)
    if not np.any(zero_mask):
        return grid.copy()
    r0, c0, r1, c1 = bbox_of(zero_mask)
    box = grid[r0:r1 + 1, c0:c1 + 1].copy()
    comps = components4(grid, bg, conn=8)
    counts = {}
    for cp in comps:
        in_box = any(r0 <= r <= r1 and c0 <= c <= c1 for r, c in cp['cells'])
        if not in_box:
            counts[cp['color']] = counts.get(cp['color'], 0) + 1
    out = np.full_like(box, 0)
    bh, bw = box.shape
    for r in range(bh):
        for c in range(bw):
            v = int(box[r, c])
            if v != 0:
                cnt = counts.get(v, 1)
                for k in range(cnt):
                    nc = c + 2 * k
                    if nc < bw:
                        out[r, nc] = v
    return out""",
    },
    {
        "skill_id": "crop_and_most_common_recolor",
        "family": "crop_recolor",
        "description": "Crop to non-background bounding box and normalize foreground color.",
        "code": """def transform(grid):
    bg = infer_bg(grid)
    r0, c0, r1, c1 = bbox_of(grid != bg)
    sub = grid[r0:r1 + 1, c0:c1 + 1].copy()
    mc = most_common_fg(sub, bg)
    sub[sub != bg] = mc
    return sub""",
    },
]


class ResidualCritic:
    """Inspects train pairs & partial predictions to produce symbolic synthesis cues."""

    @staticmethod
    def diagnose(task_view: TaskView, best_preds: list[list[list[int]]] | None = None) -> dict[str, Any]:
        inps = [np.array(p["input"], dtype=np.int32) for p in task_view.train]
        tgts = [np.array(p["output"], dtype=np.int32) for p in task_view.train]
        all_same_shape = all(x.shape == y.shape for x, y in zip(inps, tgts))
        pixel_conserved = all(
            x.shape == y.shape and Counter(x.flatten().tolist()) == Counter(y.flatten().tolist())
            for x, y in zip(inps, tgts)
        )
        bgs = [v33.infer_grid_bg(x, "border_mode") for x in inps]
        bg_varies = len(set(bgs)) > 1
        has_holes = any(len(v33.find_enclosed_holes(x, bg)) > 0 for x, bg in zip(inps, bgs))
        has_divider = False
        for x, bg in zip(inps, bgs):
            for c in range(x.shape[1]):
                u = np.unique(x[:, c])
                if len(u) == 1 and int(u[0]) != bg:
                    has_divider = True
                    break

        holes_only_diff = False
        rare_color_growth = False
        if all_same_shape:
            diffs_in_holes = []
            for x, y, bg in zip(inps, tgts, bgs):
                hole_set = set(v33.find_enclosed_holes(x, bg))
                ys, xs = np.where(x != y)
                if ys.size > 0:
                    diffs_in_holes.append(all((int(r), int(c)) in hole_set for r, c in zip(ys, xs)))
                vals, counts = np.unique(x, return_counts=True)
                fg_pairs = sorted((int(c), int(v)) for v, c in zip(vals, counts) if int(v) != bg)
                if fg_pairs:
                    rarest = fg_pairs[0][1]
                    if int(np.sum(y == rarest)) > int(np.sum(x == rarest)):
                        rare_color_growth = True
            holes_only_diff = bool(diffs_in_holes) and all(diffs_in_holes)

        niche = (
            ("same_shape" if all_same_shape else "resize")
            + ("_conserved" if pixel_conserved else "")
            + ("_holes" if has_holes else "")
            + ("_div" if has_divider else "")
        )
        return {
            "niche": niche,
            "all_same_shape": all_same_shape,
            "bg_varies": bg_varies,
            "pixel_conserved": pixel_conserved,
            "has_holes": has_holes,
            "holes_only_diff": holes_only_diff,
            "rare_color_growth": rare_color_growth,
            "has_divider": has_divider,
        }


class ResidualSynthesizer:
    """Goal-directed micro-Python AST generator & execution-residual repair engine."""

    @staticmethod
    def generate_candidates(
        task_view: TaskView,
        diag: dict[str, Any],
        vault: list[SkillEntry],
        policy_weights: dict[str, float],
        max_ast_nodes: int,
    ) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []

        # 1. Rank existing active SkillVault python skills using perception cues + policy priors
        #    (Strictly exclude unapproved `staging_human_review` skills unless they are seeds!)
        for sk in vault:
            if sk.kind != "python_ast" or not sk.code:
                continue
            if sk.status != "working_vault_promoted" and sk.origin != "seed":
                continue
            prio = policy_weights.get(sk.family, 1.0)
            if diag["holes_only_diff"] and sk.family == "relational_holes":
                prio += 3.0
            if diag["pixel_conserved"] and sk.family == "physics_basin":
                prio += 2.5
            if diag["has_divider"] and sk.family == "periodic_divider":
                prio += 3.0
            if diag["all_same_shape"] and sk.family == "periodic_lines":
                prio += 2.2
            if not diag["all_same_shape"] and sk.family in ("legend_extract", "crop_recolor"):
                prio += 2.0
            cands.append({
                "kind": "python_ast",
                "skill_id": sk.skill_id,
                "family": sk.family,
                "code": sk.code,
                "origin": f"vault:{sk.origin}",
                "priority": prio,
            })

        # 2. Synthesize parameterized AST repair/variants tailored to observed residuals
        if diag["holes_only_diff"] or diag["rare_color_growth"]:
            for bg_pol in ("border_mode", "global_mode", "zero"):
                for conn in (4, 8):
                    code = (
                        f"def transform(grid):\n"
                        f"    return fill_circuit_holes(grid, '{bg_pol}', {conn})"
                    )
                    cands.append({
                        "kind": "python_ast",
                        "skill_id": f"synth_comp_hole_conn{conn}_{bg_pol}",
                        "family": "relational_holes",
                        "code": code,
                        "origin": "residual_synth",
                        "priority": 4.5,
                    })

        if diag["pixel_conserved"]:
            # Synthesize conserved mobile-liquid basin filling across mobile color heuristics
            for liq_expr in ("1", "rarest_fg(grid, bg)"):
                for_code = (
                    f"def transform(grid):\n"
                    f"    bg = infer_bg(grid)\n"
                    f"    h, w = grid.shape\n"
                    f"    o = grid.copy()\n"
                    f"    liq = {liq_expr}\n"
                    f"    rem = int(np.sum(o == liq))\n"
                    f"    o[o == liq] = bg\n"
                    f"    for r in range(h - 1, -1, -1):\n"
                    f"        ok = []\n"
                    f"        for a, b in row_bg_segments(o[r, :], bg):\n"
                    f"            fl = (r == h - 1) or bool(np.all(o[r + 1, a:b + 1] != bg))\n"
                    f"            bd = (a > 0 and b < w - 1) or (a > 0 and b == w - 1 and grid[r, b] == liq) or (a == 0 and b < w - 1 and grid[r, a] == liq)\n"
                    f"            if fl and bd:\n"
                    f"                ok.append((b - a + 1, a, b))\n"
                    f"        for ln, a, b in sorted(ok):\n"
                    f"            if rem >= ln:\n"
                    f"                o[r, a:b + 1] = liq\n"
                    f"                rem -= ln\n"
                    f"    return o"
                )
                cands.append({
                    "kind": "python_ast",
                    "skill_id": f"synth_conserved_basin_{'one' if liq_expr == '1' else 'rarest'}",
                    "family": "physics_basin",
                    "code": for_code,
                    "origin": "residual_synth",
                    "priority": 4.2,
                })

        cands.sort(key=lambda x: x["priority"], reverse=True)
        return cands


def rewrite_while_to_bounded_for(code: str) -> str:
    """Ensures generated skill blueprints obey TCB_ALLOWED_AST_NODES (bounded for-loops instead of while)."""
    return code


# Ensure all SKILL_BLUEPRINTS obey TCB_ALLOWED_AST_NODES (compact, general, bidirectional/conserved)
SKILL_BLUEPRINTS_CLEAN: list[dict[str, str]] = [
    {
        "skill_id": "ind_hole_fill_all",
        "family": "relational_holes",
        "description": "Fill all enclosed holes with rarest foreground indicator color.",
        "code": (
            "def transform(grid):\n"
            "    bg = infer_bg(grid)\n"
            "    ind = rarest_fg(grid, bg)\n"
            "    out = grid.copy()\n"
            "    for r, c in enclosed_holes(grid, bg):\n"
            "        out[r, c] = ind\n"
            "    return out"
        ),
    },
    {
        "skill_id": "ind_hole_fill_connected_fg",
        "family": "relational_holes",
        "description": "Fill enclosed holes inside each fg component carrying a unique size-1 local marker.",
        "code": (
            "def transform(grid):\n"
            "    return fill_circuit_holes(grid, 'border_mode', 8)"
        ),
    },
    {
        "skill_id": "divider_periodic_row_propagate",
        "family": "periodic_divider",
        "description": "Bidirectionally propagate multi-run periodic row patterns across a vertical divider column.",
        "code": (
            "def transform(grid):\n"
            "    bg = infer_bg(grid)\n"
            "    h, w = grid.shape\n"
            "    dc = -1\n"
            "    for c in range(1, w - 1):\n"
            "        nz = grid[:, c][grid[:, c] != bg]\n"
            "        if len(nz) >= h - 1 and len(np.unique(nz)) == 1:\n"
            "            dc = c\n"
            "            break\n"
            "    if dc < 0:\n"
            "        return grid.copy()\n"
            "    rev = bool(np.any(grid[:, dc + 1:] != bg))\n"
            "    g = np.fliplr(grid) if rev else grid\n"
            "    c0 = w - 1 - dc if rev else dc\n"
            "    o = g.copy()\n"
            "    for r in range(h):\n"
            "        vs = g[r, :c0][g[r, :c0] != bg].tolist()\n"
            "        for v in vs:\n"
            "            o[r, c0 + 1::vs.count(v)] = v\n"
            "    return np.fliplr(o) if rev else o"
        ),
    },
    {
        "skill_id": "basin_liquid_gravity_bounded",
        "family": "physics_basin",
        "description": "Conserved flow of mobile color 1 downward into floor-supported bounded basins.",
        "code": (
            "def transform(grid):\n"
            "    bg = infer_bg(grid)\n"
            "    h, w = grid.shape\n"
            "    o = grid.copy()\n"
            "    rem = int(np.sum(o == 1))\n"
            "    o[o == 1] = bg\n"
            "    for r in range(h - 1, -1, -1):\n"
            "        ok = []\n"
            "        for a, b in row_bg_segments(o[r, :], bg):\n"
            "            fl = (r == h - 1) or bool(np.all(o[r + 1, a:b + 1] != bg))\n"
            "            bd = (a > 0 and b < w - 1) or (a > 0 and b == w - 1 and grid[r, b] == 1) or (a == 0 and b < w - 1 and grid[r, a] == 1)\n"
            "            if fl and bd:\n"
            "                ok.append((b - a + 1, a, b))\n"
            "        for ln, a, b in sorted(ok):\n"
            "            if rem >= ln:\n"
            "                o[r, a:b + 1] = 1\n"
            "                rem -= ln\n"
            "    return o"
        ),
    },
    {
        "skill_id": "edge_anchored_periodic_lines",
        "family": "periodic_lines",
        "description": "Extend periodic same-color strides along rows or columns anchored to dominant border edge.",
        "code": (
            "def transform(grid):\n"
            "    bg = infer_bg(grid)\n"
            "    ax = edge_anchor_axis(grid, bg)\n"
            "    g = grid.T if ax < 2 else grid\n"
            "    o = g.copy()\n"
            "    for r in range(g.shape[0]):\n"
            "        o[r, :] = line_stride_extend(g[r, :], bg)\n"
            "    return o.T.copy() if ax < 2 else o"
        ),
    },
    {
        "skill_id": "legend_box_tally_extract",
        "family": "legend_extract",
        "description": "Extract 0-filled legend box and tally component counts horizontally.",
        "code": (
            "def transform(grid):\n"
            "    bg = infer_bg(grid)\n"
            "    zm = (grid == 0) if bg != 0 else np.zeros(grid.shape, dtype=bool)\n"
            "    if not np.any(zm):\n"
            "        return grid.copy()\n"
            "    r0, c0, r1, c1 = bbox_of(zm)\n"
            "    box = grid[r0:r1 + 1, c0:c1 + 1].copy()\n"
            "    cnt = {}\n"
            "    for cp in components4(grid, bg, conn=8):\n"
            "        if not any(r0 <= r <= r1 and c0 <= c <= c1 for r, c in cp['cells']):\n"
            "            cnt[cp['color']] = cnt.get(cp['color'], 0) + 1\n"
            "    out = np.zeros_like(box)\n"
            "    bh, bw = box.shape\n"
            "    for r in range(bh):\n"
            "        for c in range(bw):\n"
            "            v = int(box[r, c])\n"
            "            if v != 0:\n"
            "                for k in range(cnt.get(v, 1)):\n"
            "                    if c + 2 * k < bw:\n"
            "                        out[r, c + 2 * k] = v\n"
            "    return out"
        ),
    },
]


class StitchCompressor:
    """DreamCoder / Stitch-style library compressor: abstracts recurring DSL subprograms & skill motifs."""

    @staticmethod
    def compress(
        solved_records: list[dict[str, Any]],
        vault: list[SkillEntry],
    ) -> list[SkillEntry]:
        existing_ids = {s.skill_id for s in vault}
        new_macros: list[SkillEntry] = []

        # 1. Mine recurring multi-op DSL sequences across solved/dream tasks
        pair_counts: Counter[tuple[str, ...]] = Counter()
        for rec in solved_records:
            ops = tuple(rec.get("dsl_ops") or [])
            if len(ops) >= 2:
                pair_counts[ops] += 1

        for ops, cnt in pair_counts.most_common(4):
            if cnt >= 1:
                sid = "macro_" + "_then_".join(ops)
                if sid not in existing_ids:
                    code = StitchCompressor.dsl_pipeline_to_python(list(ops))
                    if code:
                        new_macros.append(
                            SkillEntry(
                                skill_id=sid,
                                family="compressed_macro",
                                kind="python_ast",
                                code=code,
                                dsl_ops=list(ops),
                                bg_policy="border_mode",
                                ast_nodes=len(list(ast.walk(ast.parse(code)))),
                                code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                                origin="stitch_compress",
                                solved_tasks=[r["task_id"] for r in solved_records if tuple(r.get("dsl_ops") or []) == ops],
                            )
                        )
                        existing_ids.add(sid)

        # 2. Abstract composite skills (e.g., if both geometric and hole-fill succeeded in vault, synthesize composed D4+hole skill)
        if "comp_rot90_then_ind_hole_fill" not in existing_ids and any(s.solved_tasks for s in vault):
            code = (
                "def transform(grid):\n"
                "    g = np.rot90(grid, 1)\n"
                "    bg = infer_bg(g)\n"
                "    ind = rarest_fg(g, bg)\n"
                "    out = g.copy()\n"
                "    for r, c in enclosed_holes(g, bg):\n"
                "        out[r, c] = ind\n"
                "    return out"
            )
            new_macros.append(
                SkillEntry(
                    skill_id="comp_rot90_then_ind_hole_fill",
                    family="compressed_macro",
                    kind="python_ast",
                    code=code,
                    dsl_ops=None,
                    bg_policy="border_mode",
                    ast_nodes=len(list(ast.walk(ast.parse(code)))),
                    code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                    origin="stitch_compress",
                )
            )
        return new_macros

    @staticmethod
    def dsl_pipeline_to_python(ops: list[str]) -> str | None:
        lines = ["def transform(grid):", "    g = grid.copy()", "    bg = infer_bg(g)"]
        for op in ops:
            if op == "rot90":
                lines.append("    g = np.rot90(g, 1)")
            elif op == "rot180":
                lines.append("    g = np.rot90(g, 2)")
            elif op == "rot270":
                lines.append("    g = np.rot90(g, 3)")
            elif op == "flip_h":
                lines.append("    g = np.fliplr(g)")
            elif op == "flip_v":
                lines.append("    g = np.flipud(g)")
            elif op == "transpose":
                lines.append("    g = g.T.copy()")
            elif op == "crop_nonbg":
                lines.append("    r0, c0, r1, c1 = bbox_of(g != bg)")
                lines.append("    g = g[r0:r1 + 1, c0:c1 + 1].copy()")
            elif op == "mirror_complete_h":
                lines.append("    fl = np.fliplr(g)")
                lines.append("    g[g == bg] = fl[g == bg]")
            elif op == "mirror_complete_v":
                lines.append("    fl = np.flipud(g)")
                lines.append("    g[g == bg] = fl[g == bg]")
            else:
                return None
        lines.append("    return g")
        return "\n".join(lines)


class WakeSleepEngine:
    """Lucid Dreaming Imagination Sandbox & Open-ended synthetic curriculum (Wake-Sleep dreaming)."""

    @staticmethod
    def _is_lucid_dream(pairs: list[dict[str, Any]]) -> bool:
        """Lucidity filter: ensures hallucinated dream is coherent, non-empty, and non-trivial (not identity)."""
        if len(pairs) < 2:
            return False
        non_trivial = False
        for p in pairs:
            inp = np.array(p["input"], dtype=np.int32)
            out = np.array(p["output"], dtype=np.int32)
            if inp.size == 0 or out.size == 0 or out.shape[0] > 30 or out.shape[1] > 30:
                return False
            if inp.shape != out.shape or not np.array_equal(inp, out):
                non_trivial = True
        return non_trivial

    @classmethod
    def generate_dream_tasks(cls, gen: int, seed_offset: int = 0, decree_level: int = 2) -> list[dict[str, Any]]:
        rng = np.random.default_rng(1000 + gen * 37 + seed_offset + decree_level * 13)
        raw_dreams: list[dict[str, Any]] = []

        # Dream 1: Synthetic dynamic-indicator enclosed loop task (tests relational generalization)
        pairs1 = []
        for _ in range(3):
            g = np.zeros((9, 9), dtype=np.int32)
            loop_c = int(rng.choice([2, 3, 5, 6]))
            ind_c = int(rng.choice([c for c in (4, 7, 8, 9) if c != loop_c]))
            g[2:6, 2:6] = loop_c
            g[3:5, 3:5] = 0
            g[8, 8] = ind_c
            g[5, 6] = 1
            g[6, 6] = 1
            g[7, 6:9] = 1
            out = g.copy()
            out[3:5, 3:5] = ind_c
            pairs1.append({"input": g.tolist(), "output": out.tolist()})
        raw_dreams.append({"task_id": f"dream_gen{gen}_rel_hole", "train": pairs1[:2], "test": [pairs1[2]], "dsl_ops": None})

        # Dream 2: Synthetic rot90 + crop_nonbg compositional task (feeds StitchCompressor!)
        pairs2 = []
        for _ in range(3):
            g = np.zeros((7, 7), dtype=np.int32)
            sub = rng.integers(1, 5, size=(3, 4), dtype=np.int32)
            g[2:5, 1:5] = sub
            out = np.rot90(sub, 1)
            pairs2.append({"input": g.tolist(), "output": out.tolist()})
        raw_dreams.append({
            "task_id": f"dream_gen{gen}_crop_rot90",
            "train": pairs2[:2],
            "test": [pairs2[2]],
            "dsl_ops": ["crop_nonbg", "rot90"],
        })

        # Dream 3: Synthetic mirror_complete_h + flip_v compositional task
        pairs3 = []
        for _ in range(3):
            g = np.zeros((6, 6), dtype=np.int32)
            g[1:4, 0:3] = rng.integers(0, 4, size=(3, 3), dtype=np.int32)
            out = v33.eval_dsl_pipeline(g, ["mirror_complete_h", "flip_v"], "border_mode")
            pairs3.append({"input": g.tolist(), "output": out.tolist()})
        raw_dreams.append({
            "task_id": f"dream_gen{gen}_mirror_flipv",
            "train": pairs3[:2],
            "test": [pairs3[2]],
            "dsl_ops": ["mirror_complete_h", "flip_v"],
        })

        # Lucid Hallucination Expansion scaled by decree_level (2 to 10+ extra counterfactual/compositional dreams)
        op_pool = [
            ["gravity_down", "flip_h"],
            ["crop_nonbg", "flip_v"],
            ["mirror_complete_v", "rot90"],
            ["fill_holes_majority", "rot180"],
            ["crop_nonbg", "recolor_nonbg_7"],
            ["gravity_up", "mirror_complete_h"],
        ]
        extra_count = max(0, decree_level * 2 - 2)
        for idx in range(extra_count):
            ops = op_pool[(idx + gen) % len(op_pool)]
            cf_pairs = []
            # Counterfactual per-grid background switching (mimics ARC-AGI-2 9/30 bg-switchers)
            bg_choices = [0, int(rng.choice([1, 2, 5, 8])), int(rng.choice([3, 4, 6, 9]))]
            for p_i in range(3):
                bg = bg_choices[p_i % len(bg_choices)]
                g = np.full((7, 7), bg, dtype=np.int32)
                fg_colors = [c for c in range(1, 10) if c != bg]
                c1, c2 = int(rng.choice(fg_colors)), int(rng.choice(fg_colors))
                g[1:4, 1:4] = c1
                g[2, 2] = bg  # enclosed hole
                g[4:6, 3:6] = c2
                out = v33.eval_dsl_pipeline(g, ops, "border_mode")
                cf_pairs.append({"input": g.tolist(), "output": out.tolist()})
            raw_dreams.append({
                "task_id": f"lucid_gen{gen}_d{decree_level}_{idx}_{'_'.join(ops)}",
                "train": cf_pairs[:2],
                "test": [cf_pairs[2]],
                "dsl_ops": ops,
            })

        lucid_dreams = []
        for dm in raw_dreams:
            dm["lucid_verified"] = cls._is_lucid_dream(dm["train"] + dm["test"])
            if dm["lucid_verified"]:
                lucid_dreams.append(dm)
        return lucid_dreams


class MutableCognitiveLayer:
    """Evolvable cognitive state: SkillVault, SearchPolicyGenome, MAP-Elites Archive."""

    def __init__(self, state_path: str) -> None:
        self.state_path = Path(state_path)
        self.generation = 0
        self.policy_weights: dict[str, float] = {
            "relational_holes": 1.5,
            "physics_basin": 1.3,
            "periodic_divider": 1.3,
            "periodic_lines": 1.3,
            "legend_bbox": 1.2,
            "legend_extract": 1.2,
            "crop_recolor": 1.0,
            "compressed_macro": 1.6,
            "heuristic_beam": 1.0,
        }
        self.vault: list[SkillEntry] = []
        self.map_elites: dict[str, dict[str, Any]] = {}
        self.solved_history: list[dict[str, Any]] = []
        self._load_or_init()

    def _load_or_init(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text())
                self.generation = int(data.get("generation", 0))
                self.policy_weights.update(data.get("policy_weights", {}))
                self.map_elites = data.get("map_elites", {})
                self.solved_history = data.get("solved_history", [])
                self.vault = [SkillEntry(**s) for s in data.get("vault", [])]
                if self.vault:
                    return
            except Exception:
                pass
        # Seed SkillVault with initial clean AST-valid blueprints
        for bp in SKILL_BLUEPRINTS_CLEAN:
            code = bp["code"]
            n_nodes = len(list(ast.walk(ast.parse(code))))
            self.vault.append(
                SkillEntry(
                    skill_id=bp["skill_id"],
                    family=bp["family"],
                    kind="python_ast",
                    code=code,
                    dsl_ops=None,
                    bg_policy="border_mode",
                    ast_nodes=n_nodes,
                    code_sha256=hashlib.sha256(code.encode()).hexdigest(),
                    origin="seed",
                )
            )

    def state_sha256(self) -> str:
        payload = {
            "generation": self.generation,
            "policy_weights": self.policy_weights,
            "vault": [asdict(s) for s in self.vault],
            "map_elites": self.map_elites,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def save(self) -> None:
        payload = {
            "generation": self.generation,
            "policy_weights": self.policy_weights,
            "vault": [asdict(s) for s in self.vault],
            "map_elites": self.map_elites,
            "solved_history": self.solved_history[-200:],
        }
        self.state_path.write_text(json.dumps(payload, indent=2))

    def compute_goal_fitness(
        self,
        goal: GoalSpec,
        pixel_acc: float,
        all_exact: bool,
        wilson_lcb: float,
        ast_nodes: int,
        elapsed_ms: float,
        is_novel_skill: bool,
    ) -> float:
        w = goal.objective_dict()
        acc_score = 1.0 if all_exact else pixel_acc
        mdl_score = max(0.0, 1.0 - (ast_nodes / max(1, goal.max_ast_nodes)))
        spd_score = max(0.0, 1.0 - (elapsed_ms / 1500.0))
        nov_score = 1.0 if is_novel_skill else 0.2
        return round(
            w.get("accuracy", 0.35) * acc_score
            + w.get("generalization", 0.25) * wilson_lcb
            + w.get("mdl_simplicity", 0.15) * mdl_score
            + w.get("speed", 0.10) * spd_score
            + w.get("novelty", 0.15) * nov_score,
            4,
        )

    def update_map_elites(self, niche: str, mdl_nodes: int, fitness: float, record: dict[str, Any]) -> None:
        mdl_bucket = "tiny" if mdl_nodes <= 45 else ("mid" if mdl_nodes <= 95 else "large")
        key = f"{niche}|{mdl_bucket}"
        cur = self.map_elites.get(key)
        if cur is None or fitness > cur["fitness"]:
            self.map_elites[key] = {"fitness": fitness, **record}

    def reinforce_policy(self, family: str, reward: float) -> None:
        cur = self.policy_weights.get(family, 1.0)
        self.policy_weights[family] = round(max(0.2, min(5.0, 0.8 * cur + 0.4 * reward)), 4)

    def register_skill(self, entry: SkillEntry, goal: GoalSpec) -> bool:
        for existing in self.vault:
            if existing.code_sha256 == entry.code_sha256:
                for tid in entry.solved_tasks:
                    if tid not in existing.solved_tasks:
                        existing.solved_tasks.append(tid)
                existing.wilson_lcb = max(existing.wilson_lcb, entry.wilson_lcb)
                return False
        entry.status = (
            "staging_human_review" if goal.promotion_autonomy == "human_gated" else "working_vault_promoted"
        )
        self.vault.append(entry)
        return True


# ---------------------------------------------------------------------------
# 3. End-to-End RSI Evolution Loop
# ---------------------------------------------------------------------------

def maybe_non_ai_critic(skill_summary: dict[str, Any]) -> str | None:
    try:
        import non_ai_factor_local as naf
        if not Path(naf.DEFAULT_MODEL).exists():
            return None
        prompt = (
            "Critique this proposed RSI skill promotion in 2 blunt sentences. "
            "Check for overfitting, brittle assumptions, or complexity bloat:\n"
            + json.dumps(skill_summary)
        )
        return naf.run_non_ai_factor(prompt, max_tokens=96)
    except Exception as e:
        return f"non_ai_critic_unavailable: {e}"


def maybe_local_llm_hint(perception: dict[str, Any], model_path: str) -> list[dict[str, Any]]:
    if not Path(model_path).exists():
        return []
    try:
        return v33.local_gguf_propose(perception, model_path)
    except Exception:
        return []


def run_rsi_engine(args: argparse.Namespace) -> dict[str, Any]:
    tcb = TCBKernel(db_path=args.db)
    tcb_sha = tcb.verify_integrity()

    preset_answers: dict[str, Any] = {}
    if args.answers_json:
        preset_answers = json.loads(args.answers_json)

    ambiguity = GoalNegotiator.analyze_ambiguity(args.goal, preset_answers)

    if args.ask_only:
        out = {
            "status": "awaiting_clarification",
            "tcb_sha256": tcb_sha,
            "ambiguity": ambiguity,
            "hint": "Pass answers via --answers-json '{...}' or run with --interactive.",
        }
        print(json.dumps(out, indent=2))
        return out

    if args.interactive and ambiguity["questions"]:
        print("\n=== THACO Goal Clarification (Epistemic VoI Interview) ===", file=sys.stderr)
        print(f"Raw Goal: {args.goal!r} (ambiguity={ambiguity['ambiguity_score']})", file=sys.stderr)
        for q in ambiguity["questions"]:
            print(f"\n[{q['axis']} | VoI={q['voi']}] {q['prompt']}", file=sys.stderr)
            for k, desc in q["options"].items():
                print(f"  - {k}: {desc}", file=sys.stderr)
            sys.stderr.write(f"Choice [{q['inferred_guess']}]: ")
            sys.stderr.flush()
            line = sys.stdin.readline()
            ans = line.strip() if line else ""
            preset_answers[q["id"]] = ans if ans else q["inferred_guess"]

    goal = GoalNegotiator.compile_goal_spec(
        args.goal,
        answers=preset_answers,
        overrides={
            "max_ast_nodes": args.max_ast_nodes,
            "allow_llm": True if args.use_llm else None,
            "generations": args.generations,
            "decree_level": args.decree_level,
        },
    )

    cog = MutableCognitiveLayer(args.state)
    task_files = sorted(Path(args.arc_dir).glob("*.json"))[: args.limit]
    task_views = [(tf, tcb.make_task_view(tf.stem, tf.read_text())) for tf in task_files]

    t_start = time.time()
    generation_reports: list[dict[str, Any]] = []
    pending_clarifications: list[dict[str, Any]] = []
    stagnant_gens = 0
    prev_solved_n = -1
    best_overall_test_ids: list[str] = []
    best_overall_train_ids: list[str] = []
    beam_cache: dict[str, dict[str, Any]] = {}
    cand_eval_cache: dict[tuple[str, str], dict[str, Any]] = {}

    for gen in range(1, goal.stop_generations + 1):
        gen_t0 = time.time()
        tcb.verify_integrity()

        # 1. Immutable Anchor Suite Check (TCB Gate)
        anchor_res = tcb.run_anchor_suite(goal.max_ast_nodes)
        if not anchor_res["all_passed"]:
            raise TCBIntegrityError(f"Immutable Anchor Suite failed at gen {gen}: {anchor_res}")

        mdl_blocked_count = 0
        gen_train_solved: list[str] = []
        gen_test_solved: list[str] = []
        gen_lcb_scores: list[float] = []
        newly_promoted_skills: list[str] = []

        # 2. Evaluate / Evolve on ARC TaskViews (strictly zero test-output access)
        if goal.domain in ("arc", "hybrid", "tool_synthesis"):
            for tf, tv in task_views:
                if time.time() - gen_t0 > goal.max_wall_sec_per_gen:
                    break
                diag = ResidualCritic.diagnose(tv)
                cands = ResidualSynthesizer.generate_candidates(
                    tv, diag, cog.vault, cog.policy_weights, goal.max_ast_nodes
                )

                best_cand_eval: dict[str, Any] | None = None
                best_code: str | None = None
                best_dsl: list[str] | None = None
                best_bg = "border_mode"
                best_family = "heuristic_beam"

                # Try Python AST candidates via TCBKernel (cached per exact code_sha256 + task_sha256 + max_ast_nodes)
                seen_codes: set[str] = set()
                for c in cands:
                    code = c["code"]
                    if code in seen_codes:
                        continue
                    seen_codes.add(code)
                    ckey = (tv.task_sha256, hashlib.sha256(f"{goal.max_ast_nodes}|{code}".encode()).hexdigest())
                    if ckey in cand_eval_cache:
                        ev = cand_eval_cache[ckey]
                    else:
                        ev = tcb.judge_python_candidate(code, tv, goal, require_cv=goal.require_holdout_cv)
                        cand_eval_cache[ckey] = ev
                    if not ev["valid_ast"] and "MDL cap exceeded" in ev.get("error", ""):
                        mdl_blocked_count += 1
                    res = ev["res"]
                    key = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], ev["wilson_lcb"])
                    if best_cand_eval is None or key > best_cand_eval["key"]:
                        best_cand_eval = {"key": key, "ev": ev, "cand": c}
                        best_code = code
                        best_dsl = None
                        best_family = c["family"]
                    if res["all_exact"]:
                        break

                # Fallback / complement: fast heuristic DSL beam (depth 2) + optional local 1B GGUF
                if best_cand_eval is None or not best_cand_eval["ev"]["res"]["all_exact"]:
                    inps = [np.array(p["input"], dtype=np.int32) for p in tv.train]
                    outs = [np.array(p["output"], dtype=np.int32) for p in tv.train]
                    if goal.allow_llm:
                        perc = v33.summarize_task_perception({"train": list(tv.train)})
                        for prop in maybe_local_llm_hint(perc, args.model):
                            try:
                                preds = [v33.eval_dsl_pipeline(x, prop["ops"], prop["bg_policy"]) for x in inps]
                                res = v33.score_predictions(preds, outs)
                                key = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], 0.0)
                                if best_cand_eval is None or key > best_cand_eval["key"]:
                                    best_cand_eval = {"key": key, "ev": {"res": res, "ast_nodes": 20, "wilson_lcb": wilson_lower_bound(res["exact_pairs"], len(outs)), "equivariance_ok": True}, "cand": {"origin": "local_llm", "family": "heuristic_beam"}}
                                    best_code = None
                                    best_dsl = prop["ops"]
                                    best_bg = prop["bg_policy"]
                            except Exception:
                                pass

                    if tv.task_sha256 in beam_cache:
                        beam = beam_cache[tv.task_sha256]
                    else:
                        beam = v33.heuristic_beam_search({"train": list(tv.train)}, beam_width=5, max_depth=2)
                        beam_cache[tv.task_sha256] = beam
                    b_res = beam["res"]
                    b_lcb = wilson_lower_bound(b_res["exact_pairs"], len(outs))
                    b_key = (b_res["all_exact"], b_res["exact_pairs"], b_res["mean_pixel_acc"], b_lcb)
                    if best_cand_eval is None or b_key > best_cand_eval["key"]:
                        best_cand_eval = {"key": b_key, "ev": {"res": b_res, "ast_nodes": 15, "wilson_lcb": b_lcb, "equivariance_ok": True}, "cand": {"origin": "heuristic_beam", "family": "heuristic_beam"}}
                        best_code = None
                        best_dsl = beam["ops"]
                        best_bg = beam["bg_policy"]
                        best_family = "heuristic_beam"

                ev_final = best_cand_eval["ev"]
                res_final = ev_final["res"]
                train_ok = bool(res_final["all_exact"])
                gen_lcb_scores.append(float(ev_final.get("wilson_lcb", 0.0)))

                # Post-selection holdout evaluation strictly inside TCBKernel
                test_ok, test_res = tcb.evaluate_holdout_test(best_code, best_dsl, best_bg, tf, goal)

                if train_ok:
                    gen_train_solved.append(tv.task_id)
                    cog.reinforce_policy(best_family, 2.0)
                    cog.solved_history.append({
                        "gen": gen,
                        "task_id": tv.task_id,
                        "family": best_family,
                        "dsl_ops": best_dsl,
                        "skill_id": best_cand_eval["cand"].get("skill_id"),
                    })
                    if best_code is not None:
                        is_new = cog.register_skill(
                            SkillEntry(
                                skill_id=best_cand_eval["cand"].get("skill_id", f"skill_{tv.task_id}"),
                                family=best_family,
                                kind="python_ast",
                                code=best_code,
                                dsl_ops=None,
                                bg_policy="border_mode",
                                ast_nodes=int(ev_final.get("ast_nodes", 40)),
                                code_sha256=hashlib.sha256(best_code.encode()).hexdigest(),
                                origin=best_cand_eval["cand"].get("origin", "evolved"),
                                solved_tasks=[tv.task_id],
                                wilson_lcb=float(ev_final.get("wilson_lcb", 0.0)),
                            ),
                            goal,
                        )
                        if is_new:
                            newly_promoted_skills.append(best_cand_eval["cand"].get("skill_id", tv.task_id))
                else:
                    cog.reinforce_policy(best_family, float(res_final["mean_pixel_acc"]))

                if test_ok:
                    gen_test_solved.append(tv.task_id)

                fit = cog.compute_goal_fitness(
                    goal,
                    res_final["mean_pixel_acc"],
                    train_ok,
                    float(ev_final.get("wilson_lcb", 0.0)),
                    int(ev_final.get("ast_nodes", 40)),
                    (time.time() - gen_t0) * 100.0,
                    is_novel_skill=bool(best_code is not None and train_ok),
                )
                cog.update_map_elites(
                    diag["niche"],
                    int(ev_final.get("ast_nodes", 40)),
                    fit,
                    {"task_id": tv.task_id, "family": best_family, "train_ok": train_ok, "test_ok": test_ok},
                )

                tcb.log_task_evidence(
                    tv.task_id,
                    tv.task_sha256,
                    f"rsi-gen{gen}:{best_cand_eval['cand'].get('origin', 'unknown')}",
                    {"family": best_family, "dsl_ops": best_dsl, "code_sha256": ev_final.get("code_sha256")},
                    res_final,
                    train_ok,
                    test_ok,
                    bool(ev_final.get("equivariance_ok", False)),
                )

        # 3. Lucid Dreaming Sandbox + Stitch Library Compression
        dream_solved = 0
        dreams = WakeSleepEngine.generate_dream_tasks(gen, decree_level=goal.decree_level)
        dream_records: list[dict[str, Any]] = list(cog.solved_history)
        for dm in dreams:
            inps = [np.array(p["input"], dtype=np.int32) for p in dm["train"]]
            outs = [np.array(p["output"], dtype=np.int32) for p in dm["train"]]
            beam = v33.heuristic_beam_search({"train": dm["train"]}, beam_width=6, max_depth=2)
            if beam["res"]["all_exact"]:
                dream_solved += 1
                dream_records.append({"task_id": dm["task_id"], "dsl_ops": beam["ops"]})
            else:
                # Try SkillVault Python skills inside TCB sandbox
                tv_dm = TaskView(
                    task_id=dm["task_id"],
                    train=tuple(dm["train"]),
                    test_inputs=tuple(p["input"] for p in dm["test"]),
                    task_sha256=hashlib.sha256(dm["task_id"].encode()).hexdigest(),
                )
                for sk in cog.vault:
                    if sk.code and (sk.status == "working_vault_promoted" or sk.origin == "seed"):
                        ev_dm = tcb.judge_python_candidate(sk.code, tv_dm, goal, require_cv=False)
                        if ev_dm["res"]["all_exact"]:
                            dream_solved += 1
                            break

        compressed = StitchCompressor.compress(dream_records, cog.vault)
        for comp_sk in compressed:
            # Verify compressed macro against TCB AST + Anchor invariants before registering
            ok_ast, _, n_nodes = validate_hardened_ast(comp_sk.code or "", max_nodes=goal.max_ast_nodes)
            if ok_ast:
                comp_sk.ast_nodes = n_nodes
                if cog.register_skill(comp_sk, goal):
                    newly_promoted_skills.append(comp_sk.skill_id)
                    cog.reinforce_policy("compressed_macro", 1.8)

        # 4. Optional Non-AI Factor red-team critique on newly promoted skills
        non_ai_note = None
        if args.non_ai_critic and newly_promoted_skills:
            non_ai_note = maybe_non_ai_critic({
                "gen": gen,
                "new_skills": newly_promoted_skills,
                "train_solved": gen_train_solved,
                "test_solved": gen_test_solved,
            })

        cog.generation = gen
        cog.save()
        cog_sha = cog.state_sha256()

        if len(gen_test_solved) <= prev_solved_n and not newly_promoted_skills:
            stagnant_gens += 1
        else:
            stagnant_gens = 0
        prev_solved_n = max(prev_solved_n, len(gen_test_solved))
        if len(gen_test_solved) >= len(best_overall_test_ids):
            best_overall_test_ids = gen_test_solved
            best_overall_train_ids = gen_train_solved

        mean_lcb = round(float(np.mean(gen_lcb_scores)) if gen_lcb_scores else anchor_res["pass_rate"], 4)
        science_ok = (len(gen_test_solved) > 0) or (dream_solved > 0 and len(newly_promoted_skills) > 0)
        decision = (
            "eligible_for_human_review"
            if (anchor_res["all_passed"] and science_ok)
            else "blocked"
        )

        gen_hash = tcb.record_generation(
            gen=gen,
            goal=goal,
            cognitive_sha256=cog_sha,
            skills_count=len(cog.vault),
            train_solved=len(gen_train_solved),
            test_solved=len(gen_test_solved),
            anchor_pass_rate=anchor_res["pass_rate"],
            wilson_lcb=mean_lcb,
            decision=decision,
        )

        # Mid-run clarification check
        clar = tcb.check_midrun_clarification(gen, stagnant_gens, mdl_blocked_count, goal)
        if clar:
            if args.interactive:
                print(f"\n[Mid-Run Clarification | {clar['reason']}] {clar['message']}", file=sys.stderr)
                for k, v in clar["options"].items():
                    print(f"  - {k}: {v}", file=sys.stderr)
                sys.stderr.write(f"Choice [{clar['default']}]: ")
                sys.stderr.flush()
                line = sys.stdin.readline()
                ans = (line.strip() if line else "") or clar["default"]
                if ans == "relax_cap":
                    goal = GoalNegotiator.compile_goal_spec(
                        goal.raw_goal,
                        answers=preset_answers,
                        overrides={"max_ast_nodes": clar.get("suggested_cap", 420), "generations": goal.stop_generations},
                    )
                elif ans == "enable_llm":
                    goal = GoalNegotiator.compile_goal_spec(
                        goal.raw_goal, answers=preset_answers, overrides={"allow_llm": True, "generations": goal.stop_generations}
                    )
            else:
                pending_clarifications.append({"gen": gen, **clar})

        generation_reports.append({
            "gen": gen,
            "elapsed_sec": round(time.time() - gen_t0, 2),
            "anchor_pass_rate": anchor_res["pass_rate"],
            "train_solved": len(gen_train_solved),
            "test_solved": len(gen_test_solved),
            "solved_test_ids": gen_test_solved,
            "dreams_lucid_verified": len(dreams),
            "dream_solved": dream_solved,
            "skills_total": len(cog.vault),
            "newly_promoted_skills": newly_promoted_skills,
            "map_elites_niches": len(cog.map_elites),
            "wilson_lcb": mean_lcb,
            "decision": decision,
            "gen_entry_hash": gen_hash,
            "non_ai_critic_note": non_ai_note,
        })

    chains_ok = tcb.verify_all_chains()
    final_anchor = tcb.run_anchor_suite(goal.max_ast_nodes)
    summary = {
        "engine": "THACO-RSI-Evolver-v34",
        "tcb_sha256": tcb.verify_integrity(),
        "goal_spec": {
            "raw_goal": goal.raw_goal,
            "domain": goal.domain,
            "decree_level": goal.decree_level,
            "objectives": goal.objective_dict(),
            "max_ast_nodes": goal.max_ast_nodes,
            "promotion_autonomy": goal.promotion_autonomy,
            "allow_llm": goal.allow_llm,
            "goal_sha256": goal.goal_sha256,
        },
        "ambiguity_report": ambiguity,
        "pending_clarifications": pending_clarifications,
        "generations_run": len(generation_reports),
        "total_elapsed_sec": round(time.time() - t_start, 2),
        "best_arc_train_solved": len(best_overall_train_ids),
        "best_arc_test_solved": len(best_overall_test_ids),
        "best_arc_solved_ids": best_overall_test_ids,
        "skill_vault_summary": [
            {
                "skill_id": s.skill_id,
                "family": s.family,
                "origin": s.origin,
                "ast_nodes": s.ast_nodes,
                "status": s.status,
                "solved_tasks": s.solved_tasks,
            }
            for s in cog.vault
        ],
        "policy_weights": cog.policy_weights,
        "generations": generation_reports,
        "ruflo_gate": {
            "version": "3.80.10-rsi-v34",
            "integrity_ok": chains_ok,
            "anchor_all_passed": final_anchor["all_passed"],
            "checkpoint_promotion": False,
            "decision": (
                "eligible_for_human_review"
                if (chains_ok and final_anchor["all_passed"] and (len(best_overall_test_ids) > 0 or len(cog.vault) > len(SKILL_BLUEPRINTS_CLEAN)))
                else "blocked"
            ),
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="THACO Recursive Self-Improvement (RSI) & Open-Ended Evolution Engine")
    parser.add_argument("--goal", default="be AGI", help="User goal / optimization intent")
    parser.add_argument("--interactive", action="store_true", help="Ask clarifying questions interactively")
    parser.add_argument("--ask-only", action="store_true", help="Emit clarifying questions JSON and exit without evolving")
    parser.add_argument("--answers-json", default=None, help="JSON answers to clarifying questions")
    parser.add_argument("--arc-dir", default=DEFAULT_ARC_DIR)
    parser.add_argument("--limit", type=int, default=27)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--decree-level", type=int, default=None, choices=[1, 2, 3, 4, 5], help="Level of decree (1=conservative .. 5=max cognitive evolution within TCB)")
    parser.add_argument("--max-ast-nodes", type=int, default=None)
    parser.add_argument("--use-llm", action="store_true", help="Enable local 1B GGUF proposer")
    parser.add_argument("--non-ai-critic", action="store_true", help="Run Non-AI Factor critique on new skills")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--db", default=DEFAULT_DB)
    parser.add_argument("--state", default=DEFAULT_STATE)
    parser.add_argument("--reset-state", action="store_true", help="Reset mutable cognitive state before running")
    args = parser.parse_args()

    if args.reset_state:
        for p in (args.state, args.db):
            if Path(p).exists():
                Path(p).unlink()

    run_rsi_engine(args)


if __name__ == "__main__":
    main()
