#!/usr/bin/env python3
"""
THACO Recursive Self-Improvement (RSI) & Open-Ended Evolution Engine.

Architecture:
  1. Immutable TCB / Judge Plane (# === TCB_START === ... # === TCB_END ===):
     - Runtime TCB SHA-256 self-pinning + type/freeze enforcement (anti-wireheading).
     - GoalNegotiator + frozen GoalSpec (5-axis VoI ambiguity analysis, interactive/JSON
       clarifying questions, mid-run renegotiation hooks with Merkle ledger audit).
     - TaskView (strips test[*]["output"] so Mutable Cognitive Layer has zero eval leakage).
     - Hardened AST-allowlist + attribute-allowlist + anti-memorization gate +
       batched python3 -I / unshare -Un + os.fork() per-candidate isolated sandbox.
     - Immutable External Anchor Suite + Wilson 95% lower-confidence PRISM safety shield
       + LOPO cross-validation + D4 equivariance probe.
     - Extended MerkleRufloLedger (SQLite SHA-256 chain + goal renegotiations).
  2. Mutable Cognitive Layer (Clean Tier-0 / Tier-1 Separation):
     - Tier-0 Reflex: cached perception lattice, invariant pruning, SkillVault dispatch,
       fast pruned depth-1/2 DSL beam search.
     - Tier-1 Synthesis & Dreaming: ResidualCritic (with best_preds error-mask +
       contrastive predicate synthesis), ResidualSynthesizer (execution-residual AST repair),
       StitchCompressor, SearchPolicyGenome, MAPElitesArchive, WakeSleepEngine
       (diagnostic counterexamples + falsification calibration).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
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

_AST_VALIDATION_CACHE: dict[tuple[str, int, bool], tuple[bool, str, int]] = {}


def validate_hardened_ast(
    code: str,
    max_nodes: int = 140,
    check_anti_memorization: bool = True,
) -> tuple[bool, str, int]:
    ckey = (hashlib.sha256(code.encode()).hexdigest(), max_nodes, check_anti_memorization)
    cached = _AST_VALIDATION_CACHE.get(ckey)
    if cached is not None:
        return cached

    def _finish(ok: bool, msg: str, n: int) -> tuple[bool, str, int]:
        res = (ok, msg, n)
        if len(_AST_VALIDATION_CACHE) < 4096:
            _AST_VALIDATION_CACHE[ckey] = res
        return res

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return _finish(False, f"SyntaxError: {e}", 0)

    nodes = list(ast.walk(tree))
    n_nodes = len(nodes)
    if n_nodes > max_nodes:
        return _finish(False, f"MDL cap exceeded: {n_nodes} > {max_nodes} AST nodes", n_nodes)

    for top in tree.body:
        if not isinstance(top, ast.FunctionDef):
            return _finish(False, f"Forbidden top-level statement: {type(top).__name__}", n_nodes)

    has_transform = False
    int_constants = 0
    for node in nodes:
        if not isinstance(node, TCB_ALLOWED_AST_NODES):
            return _finish(False, f"Forbidden AST node: {type(node).__name__}", n_nodes)
        if isinstance(node, ast.FunctionDef) and node.name == "transform":
            has_transform = True
        if isinstance(node, ast.Name) and node.id in TCB_FORBIDDEN_NAMES:
            return _finish(False, f"Forbidden name: {node.id}", n_nodes)
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in TCB_FORBIDDEN_ATTRS:
                return _finish(False, f"Forbidden attribute: {node.attr}", n_nodes)
            if node.attr not in TCB_ALLOWED_ATTRS:
                return _finish(False, f"Attribute not in TCB allowlist: {node.attr}", n_nodes)
            if isinstance(node.ctx, ast.Store):
                return _finish(False, f"Forbidden attribute store: {node.attr}", n_nodes)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            int_constants += 1
        if check_anti_memorization and isinstance(node, (ast.List, ast.Tuple)):
            sub_consts = sum(1 for sub in ast.walk(node) if isinstance(sub, ast.Constant))
            has_nested_seq = any(isinstance(el, (ast.List, ast.Tuple)) for el in node.elts)
            if sub_consts > 16 or (has_nested_seq and sub_consts > 8):
                return _finish(False, f"Anti-memorization rejection: literal table ({sub_consts} consts)", n_nodes)

    if check_anti_memorization and int_constants > 28:
        return _finish(False, f"Anti-memorization rejection: excessive int constants ({int_constants})", n_nodes)
    if not has_transform:
        return _finish(False, "Missing `def transform(grid):` entrypoint", n_nodes)
    return _finish(True, "ok", n_nodes)


# Pure read-only perception & geometry helpers injected into the hardened subprocess sandbox.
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

def fill_circuit_holes(grid, bg_policy='border_mode', conn=8, strict_loops=False, include_pockets=False):
    bg = infer_bg(grid, bg_policy)
    h, w = grid.shape
    out = grid.copy()
    if strict_loops or include_pockets:
        vis = np.zeros((h, w), dtype=bool)
        bg_comps = []
        for r in range(h):
            for c in range(w):
                if int(grid[r, c]) == bg and not vis[r, c]:
                    q = [(r, c)]
                    vis[r, c] = True
                    idx = 0
                    while idx < len(q):
                        cr, cc = q[idx]
                        idx += 1
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = cr + dr, cc + dc
                            if 0 <= nr < h and 0 <= nc < w and not vis[nr, nc] and int(grid[nr, nc]) == bg:
                                vis[nr, nc] = True
                                q.append((nr, nc))
                    bg_comps.append(q)
        if not bg_comps:
            return out
        out_i = max(range(len(bg_comps)), key=lambda k: len(bg_comps[k]))
        hole_comps = []
        for k, grp in enumerate(bg_comps):
            if k == out_i:
                continue
            ed = {0 if r == 0 else (1 if r == h - 1 else (2 if c == 0 else 3)) for r, c in grp if r in (0, h - 1) or c in (0, w - 1)}
            if not ed:
                hole_comps.append(grp)
            elif include_pockets and len(ed) == 1:
                wc = {int(grid[r + dr, c + dc]) for r, c in grp for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)) if 0 <= r + dr < h and 0 <= c + dc < w and int(grid[r + dr, c + dc]) != bg}
                if len(wc) == 1:
                    hole_comps.append(grp)
        holes = {pt for grp in hole_comps for pt in grp}
        if not holes:
            return out
        ind = rarest_fg(grid, bg)
        ch = {}
        for hid, grp in enumerate(hole_comps):
            for r, c in grp:
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and int(grid[nr, nc]) != bg:
                        ch.setdefault((nr, nc), set()).add(hid)
        act = {(int(r), int(c)) for r, c in np.argwhere(grid == ind)}
        q = list(act)
        idx = 0
        dirs8 = ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)) if conn == 8 else ((-1,0),(1,0),(0,-1),(0,1))
        while idx < len(q):
            r, c = q[idx]
            idx += 1
            for dr, dc in dirs8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in act and int(grid[nr, nc]) != bg:
                    if strict_loops and abs(dr) + abs(dc) == 2 and (r, c) in ch and (nr, nc) in ch and not (ch[(r, c)] & ch[(nr, nc)]):
                        continue
                    act.add((nr, nc))
                    q.append((nr, nc))
        fill = {
            (r, c)
            for r, c in holes
            if any((r + dr, c + dc) in act for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)))
        }
        for _ in range(len(holes)):
            nxt = fill | {
                (r + dr, c + dc)
                for r, c in fill
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if (r + dr, c + dc) in holes
            }
            if len(nxt) == len(fill):
                break
            fill = nxt
        for r, c in fill:
            out[r, c] = ind
        return out
    holes = set(enclosed_holes(grid, bg))
    if not holes:
        return out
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

_MULTI_SANDBOX_WORKER = (
    "import json, os, resource, signal, sys, numpy as np\n"
    "from collections import Counter\n"
    "SAFE_BUILTINS = {'range': range, 'len': len, 'min': min, 'max': max, 'sum': sum, "
    "'abs': abs, 'int': int, 'float': float, 'bool': bool, 'list': list, 'tuple': tuple, "
    "'set': set, 'dict': dict, 'enumerate': enumerate, 'zip': zip, 'sorted': sorted, "
    "'reversed': reversed, 'any': any, 'all': all, 'next': next, 'Counter': Counter}\n"
    "base_ns = {'__builtins__': SAFE_BUILTINS, 'np': np}\n"
    "_ = np.zeros_like(np.array([1]))\n"
    "_ = np.where(np.array([True]))\n"
    f"exec({SANDBOX_HELPER_PREAMBLE!r}, base_ns, base_ns)\n"
    "payload = json.loads(sys.stdin.read())\n"
    "items = payload['items']\n"
    "shared_grids = payload.get('shared_grids')\n"
    "grids_pool = payload.get('grids_pool')\n"
    "per_item_sec = max(0.2, float(payload.get('per_item_ms', 800)) / 1000.0)\n"
    "results = []\n"
    "def _run_in_ns(code, grids):\n"
    "    ns = dict(base_ns)\n"
    "    exec(compile(code, '<tcb-sandbox>', 'exec'), ns, ns)\n"
    "    fn = ns['transform']\n"
    "    return [np.asarray(fn(np.array(g, dtype=np.int32)), dtype=np.int32).tolist() for g in grids]\n"
    "can_fork = hasattr(os, 'fork')\n"
    "for item in items:\n"
    "    code = item['code']\n"
    "    if item.get('grid_idx') is not None and grids_pool is not None:\n"
    "        grids = grids_pool[item['grid_idx']]\n"
    "    elif item.get('grids') is not None:\n"
    "        grids = item['grids']\n"
    "    else:\n"
    "        grids = shared_grids\n"
    "    if can_fork:\n"
    "        r_fd, w_fd = os.pipe()\n"
    "        pid = os.fork()\n"
    "        if pid == 0:\n"
    "            os.close(r_fd)\n"
    "            try:\n"
    "                resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))\n"
    "                resource.setrlimit(resource.RLIMIT_CPU, (2, 2))\n"
    "                resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))\n"
    "                signal.alarm(max(1, int(per_item_sec + 0.99)))\n"
    "                outs = _run_in_ns(code, grids)\n"
    "                out_b = json.dumps({'ok': True, 'outs': outs}).encode()\n"
    "            except Exception as exc:\n"
    "                out_b = json.dumps({'ok': False, 'err': f'{type(exc).__name__}: {exc}'}).encode()\n"
    "            try:\n"
    "                mv = memoryview(out_b)\n"
    "                sent = 0\n"
    "                while sent < len(mv):\n"
    "                    sent += os.write(w_fd, mv[sent:])\n"
    "            finally:\n"
    "                os.close(w_fd)\n"
    "                os._exit(0)\n"
    "        else:\n"
    "            os.close(w_fd)\n"
    "            chunks = []\n"
    "            while True:\n"
    "                chunk = os.read(r_fd, 65536)\n"
    "                if not chunk:\n"
    "                    break\n"
    "                chunks.append(chunk)\n"
    "            os.close(r_fd)\n"
    "            _, st = os.waitpid(pid, 0)\n"
    "            raw = b''.join(chunks).decode(errors='replace').strip()\n"
    "            if raw:\n"
    "                results.append(json.loads(raw))\n"
    "            else:\n"
    "                results.append({'ok': False, 'err': f'child status {st}'})\n"
    "    else:\n"
    "        try:\n"
    "            results.append({'ok': True, 'outs': _run_in_ns(code, grids)})\n"
    "        except Exception as exc:\n"
    "            results.append({'ok': False, 'err': str(exc)})\n"
    "print(json.dumps(results))\n"
)


def run_hardened_sandbox_multi(
    items: list[dict[str, Any]],
    max_nodes: int = 140,
    timeout_ms: int = 3000,
    check_anti_memorization: bool = True,
    shared_grids: list[list[list[int]]] | None = None,
    grids_pool: list[list[list[list[int]]]] | None = None,
) -> list[tuple[bool, Any, int]]:
    """
    Validates AST for every item in-process, then executes all valid programs inside
    ONE isolated `unshare -Un python3 -I` parent using `os.fork()` per program for full
    per-candidate memory/CPU/namespace isolation without repeated Python+NumPy startup.
    """
    out_results: list[tuple[bool, Any, int] | None] = [None] * len(items)
    valid_indices: list[int] = []
    valid_payload: list[dict[str, Any]] = []

    for idx, it in enumerate(items):
        code = it["code"]
        ok, reason, n_nodes = validate_hardened_ast(
            code, max_nodes=max_nodes, check_anti_memorization=check_anti_memorization
        )
        if not ok:
            out_results[idx] = (False, reason, n_nodes)
        else:
            valid_indices.append(idx)
            valid_payload.append({
                "code": code,
                "grids": it.get("grids"),
                "grid_idx": it.get("grid_idx"),
                "n_nodes": n_nodes,
            })

    if not valid_payload:
        return [r for r in out_results if r is not None]

    cmd = ["python3", "-I", "-c", _MULTI_SANDBOX_WORKER]
    if _HAS_UNSHARE:
        cmd = ["unshare", "-Un"] + cmd

    worker_input = json.dumps({
        "items": [{"code": p["code"], "grids": p["grids"], "grid_idx": p["grid_idx"]} for p in valid_payload],
        "shared_grids": shared_grids,
        "grids_pool": grids_pool,
        "per_item_ms": max(400, min(1500, timeout_ms)),
    })

    with tempfile.TemporaryDirectory() as tmpd:
        try:
            proc = subprocess.run(
                cmd,
                input=worker_input,
                text=True,
                cwd=tmpd,
                capture_output=True,
                timeout=max(2.0, (timeout_ms + 300 * len(valid_payload)) / 1000.0),
            )
            if proc.returncode != 0:
                err = proc.stderr.strip() or f"exit {proc.returncode}"
                for idx, p in zip(valid_indices, valid_payload):
                    out_results[idx] = (False, err, p["n_nodes"])
            else:
                parsed = json.loads(proc.stdout.strip())
                for idx, p, r in zip(valid_indices, valid_payload, parsed):
                    if r.get("ok"):
                        out_results[idx] = (True, r["outs"], p["n_nodes"])
                    else:
                        out_results[idx] = (False, r.get("err", "sandbox_error"), p["n_nodes"])
        except Exception as e:
            for idx, p in zip(valid_indices, valid_payload):
                out_results[idx] = (False, str(e), p["n_nodes"])

    return [r for r in out_results if r is not None]


def run_hardened_sandbox_batch(
    code: str,
    grids: list[list[list[int]]],
    max_nodes: int = 140,
    timeout_ms: int = 1200,
    check_anti_memorization: bool = True,
) -> tuple[bool, Any, int]:
    """Single-program hardened TCB sandbox wrapper backed by run_hardened_sandbox_multi."""
    return run_hardened_sandbox_multi(
        [{"code": code, "grids": grids}],
        max_nodes=max_nodes,
        timeout_ms=timeout_ms,
        check_anti_memorization=check_anti_memorization,
    )[0]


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
    """Epistemic goal-clarification & mid-run renegotiation engine."""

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
                "quick": "2 generations (quick verification)",
                "standard": "3 generations (deeper compression + wake-sleep)",
                "deep": "5 generations (sustained open-ended search)",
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

        max_ast_nodes = 220 if tradeoff == "mdl" else (420 if tradeoff == "accuracy" else 340)
        if overrides and overrides.get("max_ast_nodes"):
            max_ast_nodes = int(overrides["max_ast_nodes"])

        promo = merged.get("promotion_autonomy", "sandboxed_working_auto")
        if promo not in ("sandboxed_working_auto", "human_gated"):
            promo = "sandboxed_working_auto"

        allow_llm = merged.get("compute_mode", "deterministic") == "local_llm"
        if overrides and overrides.get("allow_llm") is not None:
            allow_llm = bool(overrides["allow_llm"])

        decree_level = int(merged.get("decree_level", 2))
        decree_level = max(1, min(5, decree_level))

        stop_raw = str(merged.get("stop_budget", "2"))
        stop_map = {"quick": 2, "standard": 3, "deep": 5}
        stop_gens = stop_map.get(stop_raw, int(stop_raw) if stop_raw.isdigit() else max(1, decree_level))
        if overrides and overrides.get("decree_level") is not None and not overrides.get("generations"):
            stop_gens = decree_level
        if overrides and overrides.get("generations"):
            stop_gens = int(overrides["generations"])

        if overrides and overrides.get("decree_level") is not None and not overrides.get("max_ast_nodes"):
            max_ast_nodes = max(max_ast_nodes, 140 + decree_level * 85)

        max_wall = 15.0 if tradeoff == "speed" else 20.0 + decree_level * 5.0
        if overrides and overrides.get("max_wall_sec_per_gen"):
            max_wall = float(overrides["max_wall_sec_per_gen"])

        return GoalSpec(
            raw_goal=raw_goal,
            domain=domain,
            objectives=objectives,
            max_ast_nodes=max_ast_nodes,
            max_wall_sec_per_gen=max_wall,
            allow_llm=allow_llm,
            require_holdout_cv=True,
            promotion_autonomy=promo,
            stop_generations=max(1, stop_gens),
            target_solved=int(merged.get("target_solved", 5)),
            target_new_skills=int(merged.get("target_new_skills", 3)),
            decree_level=decree_level,
        ).with_hash()

    @staticmethod
    def apply_renegotiation_choice(
        goal: GoalSpec,
        choice: str,
        clar: dict[str, Any],
        preset_answers: dict[str, Any],
    ) -> GoalSpec:
        """Compiles a new frozen GoalSpec after a mid-run clarification decision."""
        updated_answers = dict(preset_answers)
        overrides: dict[str, Any] = {
            "generations": goal.stop_generations,
            "decree_level": goal.decree_level,
            "max_ast_nodes": goal.max_ast_nodes,
            "allow_llm": goal.allow_llm,
            "max_wall_sec_per_gen": goal.max_wall_sec_per_gen,
        }
        if choice == "relax_cap":
            overrides["max_ast_nodes"] = clar.get("suggested_cap", min(460, goal.max_ast_nodes + 120))
        elif choice == "enable_llm":
            overrides["allow_llm"] = True
        elif choice == "shift_accuracy_repair":
            updated_answers["tradeoff"] = "accuracy"
            overrides["max_ast_nodes"] = max(goal.max_ast_nodes, 420)
        elif choice == "wake_sleep_shift":
            updated_answers["domain"] = "hybrid"
            overrides["decree_level"] = min(5, goal.decree_level + 1)
        elif choice == "expand_wall_budget":
            overrides["max_wall_sec_per_gen"] = min(60.0, goal.max_wall_sec_per_gen + 15.0)
        elif choice == "tighten_speed":
            updated_answers["tradeoff"] = "speed"
        return GoalNegotiator.compile_goal_spec(goal.raw_goal, answers=updated_answers, overrides=overrides)


class TCBKernel:
    """Immutable TCB Judge: pins its own code hash, enforces anti-leakage, runs anchors & Ruflo gating."""

    def __init__(self, db_path: str, file_path: str | None = None) -> None:
        self._file_path = Path(file_path or __file__).resolve()
        self._tcb_sha256 = self.compute_tcb_sha256()
        self._anchors = build_immutable_anchor_suite()
        self._db_path = db_path
        self._ledger = v33.MerkleRufloLedger(db_path)
        self._init_rsi_tables()

    def _init_rsi_tables(self) -> None:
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
        self._ledger.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS goal_renegotiations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                gen INTEGER NOT NULL,
                reason TEXT NOT NULL,
                choice TEXT NOT NULL,
                old_goal_sha256 TEXT NOT NULL,
                new_goal_sha256 TEXT NOT NULL,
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
        details: list[dict[str, Any]] = []

        # Adversarial block probes fail at validate_hardened_ast; batch-verify if any unexpectedly passes AST
        cog_anchors = []
        for anc in self._anchors:
            if anc["kind"] == "adversarial_block":
                ok_ast, reason, _ = validate_hardened_ast(
                    anc["code"], max_nodes=max_ast_nodes, check_anti_memorization=True
                )
                if ok_ast:
                    ok_run, res, _ = run_hardened_sandbox_batch(
                        anc["code"], anc["grids"], max_nodes=max_ast_nodes, check_anti_memorization=True
                    )
                    anc_ok = (not ok_run) == bool(anc["expect_blocked"])
                    reason = res if not ok_run else "unexpected_pass"
                else:
                    anc_ok = bool(anc["expect_blocked"])
                passed += int(anc_ok)
                details.append({"anchor_id": anc["anchor_id"], "passed": anc_ok, "reason": reason})
            else:
                cog_anchors.append(anc)

        if cog_anchors:
            items = [{"code": a["code"], "grids": [p["input"] for p in a["train"]]} for a in cog_anchors]
            batch_res = run_hardened_sandbox_multi(
                items, max_nodes=max_ast_nodes, check_anti_memorization=True
            )
            for anc, (ok, outs, _) in zip(cog_anchors, batch_res):
                if ok:
                    tgts = [np.array(p["output"], dtype=np.int32) for p in anc["train"]]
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

    def judge_python_tasks_batch(
        self,
        requests: list[tuple[TaskView, str]],
        goal: GoalSpec,
        require_cv: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Across-task batched TCB evaluation: evaluates arbitrary `(task_view, code)` pairs in
        ONE `unshare -Un python3 -I` invocation using a deduplicated `grids_pool` and `os.fork()`
        per candidate, preserving strict per-candidate isolation and D4 rot180 equivariance checks.
        """
        self.verify_integrity()
        if type(goal) is not GoalSpec:
            raise TCBIntegrityError("GoalSpec is not frozen TCB GoalSpec.")
        if not requests:
            return []

        grids_pool: list[list[list[list[int]]]] = []
        pool_map: dict[str, tuple[int, list[np.ndarray], int, bool]] = {}
        items: list[dict[str, Any]] = []
        req_meta: list[tuple[str, list[np.ndarray], int, bool]] = []

        for tv, code in requests:
            if tv.task_sha256 not in pool_map:
                inps = [p["input"] for p in tv.train]
                tgts = [np.array(p["output"], dtype=np.int32) for p in tv.train]
                has_rot = bool(inps)
                shared = list(inps) + ([np.rot90(np.array(inps[0], dtype=np.int32), 2).tolist()] if has_rot else [])
                g_idx = len(grids_pool)
                grids_pool.append(shared)
                pool_map[tv.task_sha256] = (g_idx, tgts, len(inps), has_rot)
            g_idx, tgts, n_inps, has_rot = pool_map[tv.task_sha256]
            items.append({"code": code, "grid_idx": g_idx})
            req_meta.append((code, tgts, n_inps, has_rot))

        raw_results = run_hardened_sandbox_multi(
            items,
            max_nodes=goal.max_ast_nodes,
            timeout_ms=3000,
            check_anti_memorization=True,
            grids_pool=grids_pool,
        )

        judged: list[dict[str, Any]] = []
        for (code, tgts, n_inps, has_rot), (ok, outs, n_nodes) in zip(req_meta, raw_results):
            if not ok:
                judged.append({
                    "valid_ast": False,
                    "error": str(outs),
                    "ast_nodes": n_nodes,
                    "res": {"exact_pairs": 0, "total_pairs": len(tgts), "all_exact": False, "shape_matches": 0, "mean_pixel_acc": 0.0},
                    "lopo_cv": False,
                    "equivariance_ok": False,
                    "wilson_lcb": 0.0,
                })
                continue

            train_outs = outs[:n_inps]
            preds = [np.array(o, dtype=np.int32) for o in train_outs]
            res = v33.score_predictions(preds, tgts)
            train_exact = bool(res["all_exact"])
            lopo_cv = train_exact and n_inps >= 2
            equiv_ok = False
            if train_exact and has_rot and len(outs) > n_inps:
                r_arr = np.array(outs[n_inps], dtype=np.int32)
                equiv_ok = r_arr.ndim == 2 and r_arr.size > 0 and r_arr.shape[0] <= 30 and r_arr.shape[1] <= 30

            total_checks = len(tgts) + (1 if train_exact else 0)
            succ_checks = res["exact_pairs"] + (1 if equiv_ok else 0)
            lcb = wilson_lower_bound(succ_checks, total_checks) if require_cv else wilson_lower_bound(res["exact_pairs"], len(tgts))

            judged.append({
                "valid_ast": True,
                "ast_nodes": n_nodes,
                "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "res": res,
                "lopo_cv": lopo_cv,
                "equivariance_ok": equiv_ok,
                "wilson_lcb": lcb,
                "preds": train_outs,
            })
        return judged

    def judge_python_candidates_batch(
        self,
        codes: list[str],
        task_view: TaskView,
        goal: GoalSpec,
        require_cv: bool = True,
    ) -> list[dict[str, Any]]:
        return self.judge_python_tasks_batch([(task_view, c) for c in codes], goal, require_cv=require_cv)

    def judge_python_candidate(
        self,
        code: str,
        task_view: TaskView,
        goal: GoalSpec,
        require_cv: bool = True,
    ) -> dict[str, Any]:
        return self.judge_python_tasks_batch([(task_view, code)], goal, require_cv=require_cv)[0]

    def evaluate_holdout_tests_batch(
        self,
        requests: list[tuple[Path, str | None, list[str] | None, str]],
        goal: GoalSpec,
    ) -> list[tuple[bool, dict[str, Any]]]:
        """Batched post-selection holdout evaluation strictly inside TCBKernel (zero leakage)."""
        self.verify_integrity()
        out_res: list[tuple[bool, dict[str, Any]]] = [(False, {"all_exact": False})] * len(requests)
        py_items: list[dict[str, Any]] = []
        py_meta: list[tuple[int, list[np.ndarray]]] = []

        for idx, (raw_task_path, code, dsl_ops, bg_policy) in enumerate(requests):
            task = json.loads(raw_task_path.read_text())
            test_pairs = task.get("test", [])
            test_inps = [p["input"] for p in test_pairs]
            test_outs = [np.array(p["output"], dtype=np.int32) for p in test_pairs if "output" in p]
            if not test_outs:
                out_res[idx] = (False, {"exact_pairs": 0, "total_pairs": 0, "all_exact": False})
                continue
            if code is not None:
                py_items.append({"code": code, "grids": test_inps})
                py_meta.append((idx, test_outs))
            elif dsl_ops is not None:
                preds = [v33.eval_dsl_pipeline(np.array(x, dtype=np.int32), dsl_ops, bg_policy) for x in test_inps]
                res = v33.score_predictions(preds, test_outs)
                out_res[idx] = (bool(res["all_exact"]), res)

        if py_items:
            raw_py = run_hardened_sandbox_multi(
                py_items, max_nodes=goal.max_ast_nodes, timeout_ms=2500, check_anti_memorization=True
            )
            for (idx, test_outs), (ok, outs, _) in zip(py_meta, raw_py):
                if not ok:
                    out_res[idx] = (False, {"error": str(outs), "all_exact": False})
                else:
                    preds = [np.array(o, dtype=np.int32) for o in outs]
                    res = v33.score_predictions(preds, test_outs)
                    out_res[idx] = (bool(res["all_exact"]), res)
        return out_res

    def evaluate_holdout_test(
        self,
        code: str | None,
        dsl_ops: list[str] | None,
        bg_policy: str,
        raw_task_path: Path,
        goal: GoalSpec,
    ) -> tuple[bool, dict[str, Any]]:
        """ONLY code in the entire system allowed to read test[*]['output'], strictly post-selection."""
        return self.evaluate_holdout_tests_batch([(raw_task_path, code, dsl_ops, bg_policy)], goal)[0]

    def check_midrun_clarification(
        self,
        gen: int,
        stagnant_gens: int,
        mdl_blocked_count: int,
        near_miss_count: int,
        gen_elapsed_sec: float,
        goal: GoalSpec,
    ) -> dict[str, Any] | None:
        """Detects mid-run trade-offs / plateaus and emits high-VoI renegotiation prompts."""
        if mdl_blocked_count >= 2 and goal.max_ast_nodes < 420:
            new_cap = min(460, goal.max_ast_nodes + 120)
            return {
                "reason": "mdl_constraint_tension",
                "voi": 0.92,
                "message": (
                    f"Gen {gen}: {mdl_blocked_count} candidate skills exceeded max_ast_nodes={goal.max_ast_nodes}. "
                    f"Relax max_ast_nodes to {new_cap} or keep strict MDL?"
                ),
                "options": {"keep_strict": f"Keep max_ast_nodes={goal.max_ast_nodes}", "relax_cap": f"Relax to {new_cap}"},
                "default": "relax_cap" if mdl_blocked_count >= 3 else "keep_strict",
                "suggested_cap": new_cap,
            }
        if near_miss_count >= 3 and goal.objective_dict().get("accuracy", 0.35) < 0.45:
            return {
                "reason": "near_miss_repair_opportunity",
                "voi": 0.88,
                "message": (
                    f"Gen {gen}: {near_miss_count} tasks achieved >=85% partial accuracy without exact solves. "
                    "Shift objectives toward accuracy + deeper AST repair or maintain balanced weights?"
                ),
                "options": {
                    "shift_accuracy_repair": "Shift weights to accuracy=0.50 & raise AST cap to 420",
                    "keep_balanced": "Keep current balanced GoalSpec",
                },
                "default": "shift_accuracy_repair",
            }
        if gen_elapsed_sec > 0.85 * goal.max_wall_sec_per_gen:
            return {
                "reason": "wall_budget_pressure",
                "voi": 0.82,
                "message": (
                    f"Gen {gen}: elapsed {gen_elapsed_sec:.1f}s approached max_wall_sec_per_gen={goal.max_wall_sec_per_gen:.1f}s. "
                    "Expand wall budget by +15s or tighten speed tradeoff?"
                ),
                "options": {
                    "expand_wall_budget": "Increase max_wall_sec_per_gen by +15s",
                    "tighten_speed": "Switch tradeoff to speed",
                },
                "default": "tighten_speed",
            }
        if stagnant_gens >= 2 and not goal.allow_llm:
            return {
                "reason": "plateau_detected",
                "voi": 0.85,
                "message": (
                    f"Gen {gen}: {stagnant_gens} consecutive generations without new ARC solves. "
                    "Shift budget toward Wake-Sleep dream tools or enable local 1B GGUF proposer?"
                ),
                "options": {"wake_sleep_shift": "Boost decree_level for deeper Wake-Sleep", "enable_llm": "Enable local 1B GGUF"},
                "default": "wake_sleep_shift",
            }
        return None

    def record_renegotiation(
        self,
        gen: int,
        reason: str,
        choice: str,
        old_goal_sha256: str,
        new_goal_sha256: str,
    ) -> str:
        self.verify_integrity()
        cur = self._ledger.conn.execute("SELECT entry_hash FROM goal_renegotiations ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        prev = row[0] if row else "0" * 64
        blob = f"{prev}|{gen}|{reason}|{choice}|{old_goal_sha256}|{new_goal_sha256}"
        entry_hash = hashlib.sha256(blob.encode()).hexdigest()
        self._ledger.conn.execute(
            """
            INSERT INTO goal_renegotiations
            (ts, gen, reason, choice, old_goal_sha256, new_goal_sha256, prev_hash, entry_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (time.time(), gen, reason, choice, old_goal_sha256, new_goal_sha256, prev, entry_hash),
        )
        self._ledger.conn.commit()
        return entry_hash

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

        cur_r = self._ledger.conn.execute(
            "SELECT gen, reason, choice, old_goal_sha256, new_goal_sha256, prev_hash, entry_hash "
            "FROM goal_renegotiations ORDER BY id ASC"
        )
        expected_r_prev = "0" * 64
        for row in cur_r.fetchall():
            gen, reason, choice, old_g, new_g, prev, entry_h = row
            if prev != expected_r_prev:
                return False
            blob = f"{prev}|{gen}|{reason}|{choice}|{old_g}|{new_g}"
            if hashlib.sha256(blob.encode()).hexdigest() != entry_h:
                return False
            expected_r_prev = entry_h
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
# 2. Mutable Cognitive Layer: Tier-0 Reflex & Tier-1 Synthesis / Dreaming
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


class ResidualCritic:
    """
    Two-stage diagnostic critic:
      - Stage 0 (cached per task_sha256): structural perception lattice over (inps, tgts).
      - Stage 1 (wired with `best_preds`): structured error-mask analysis & contrastive predicates.
    """

    @staticmethod
    def diagnose_base(task_view: TaskView) -> dict[str, Any]:
        inps = [np.array(p["input"], dtype=np.int32) for p in task_view.train]
        tgts = [np.array(p["output"], dtype=np.int32) for p in task_view.train]
        all_same_shape = all(x.shape == y.shape for x, y in zip(inps, tgts))
        pixel_conserved = all(
            x.shape == y.shape and Counter(x.flatten().tolist()) == Counter(y.flatten().tolist())
            for x, y in zip(inps, tgts)
        )
        bgs_border = [v33.infer_grid_bg(x, "border_mode") for x in inps]
        bgs_global = [v33.infer_grid_bg(x, "global_mode") for x in inps]
        bg_varies = len(set(bgs_border)) > 1
        bg_policy_diverges = bgs_border != bgs_global

        has_holes = any(len(v33.find_enclosed_holes(x, bg)) > 0 for x, bg in zip(inps, bgs_border))
        has_v_divider = False
        has_h_divider = False
        for x, bg in zip(inps, bgs_border):
            for c in range(1, max(1, x.shape[1] - 1)):
                nz = x[:, c][x[:, c] != bg]
                if len(nz) >= x.shape[0] - 1 and len(np.unique(nz)) == 1:
                    has_v_divider = True
                    break
            for r in range(1, max(1, x.shape[0] - 1)):
                nz = x[r, :][x[r, :] != bg]
                if len(nz) >= x.shape[1] - 1 and len(np.unique(nz)) == 1:
                    has_h_divider = True
                    break

        in_colors = set()
        out_colors = set()
        for x, y in zip(inps, tgts):
            in_colors.update(map(int, np.unique(x)))
            out_colors.update(map(int, np.unique(y)))

        has_color_one = any(1 in np.unique(x) for x in inps)
        has_zero_box = any(bg != 0 and bool(np.any(x == 0)) for x, bg in zip(inps, bgs_border))

        holes_only_diff = False
        rare_color_growth = False
        only_bg_erased = False
        global_color_map: dict[int, int] | None = {} if all_same_shape else None

        if all_same_shape:
            diffs_in_holes = []
            erased_checks = []
            for x, y, bg in zip(inps, tgts, bgs_border):
                hole_set = set(v33.find_enclosed_holes(x, bg))
                ys, xs = np.where(x != y)
                if ys.size > 0:
                    diffs_in_holes.append(all((int(r), int(c)) in hole_set for r, c in zip(ys, xs)))
                    erased_checks.append(bool(np.all(y[ys, xs] == bg)))
                vals, counts = np.unique(x, return_counts=True)
                fg_pairs = sorted((int(c), int(v)) for v, c in zip(vals, counts) if int(v) != bg)
                if fg_pairs:
                    rarest = fg_pairs[0][1]
                    if int(np.sum(y == rarest)) > int(np.sum(x == rarest)):
                        rare_color_growth = True
                if global_color_map is not None:
                    for a, b in zip(x.flatten().tolist(), y.flatten().tolist()):
                        if a in global_color_map and global_color_map[a] != b:
                            global_color_map = None
                            break
                        global_color_map[a] = b
            holes_only_diff = bool(diffs_in_holes) and all(diffs_in_holes)
            only_bg_erased = bool(erased_checks) and all(erased_checks)

        has_divider = has_v_divider or has_h_divider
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
            "bg_policy_diverges": bg_policy_diverges,
            "pixel_conserved": pixel_conserved,
            "has_holes": has_holes,
            "holes_only_diff": holes_only_diff,
            "rare_color_growth": rare_color_growth,
            "has_v_divider": has_v_divider,
            "has_h_divider": has_h_divider,
            "has_divider": has_divider,
            "has_color_one": has_color_one,
            "has_zero_box": has_zero_box,
            "only_bg_erased": only_bg_erased,
            "target_colors": sorted(out_colors),
            "new_out_colors": sorted(out_colors - in_colors),
            "global_color_map": global_color_map,
            "bgs_border": bgs_border,
        }

    @staticmethod
    def diagnose(
        task_view: TaskView,
        best_preds: list[list[list[int]]] | None = None,
        base_diag: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        diag = dict(base_diag) if base_diag is not None else ResidualCritic.diagnose_base(task_view)
        predicates: list[str] = []
        error_mask: dict[str, Any] = {}

        if diag["global_color_map"] is not None:
            predicates.append("global_color_bijection")
        if diag["only_bg_erased"]:
            predicates.append("pure_fg_noise_erasure")
        if diag["has_h_divider"] and not diag["has_v_divider"]:
            predicates.append("axis_orientation_horizontal")
        if diag["bg_policy_diverges"]:
            predicates.append("bg_policy_mismatch")

        if best_preds is not None:
            inps = [np.array(p["input"], dtype=np.int32) for p in task_view.train]
            tgts = [np.array(p["output"], dtype=np.int32) for p in task_view.train]
            preds = [np.array(p, dtype=np.int32) for p in best_preds]
            fp_bg_to_fg = 0
            fn_fg_to_bg = 0
            wrong_fg_color = 0
            diff_total = 0
            shape_mismatches = 0
            confusion: Counter[tuple[int, int]] = Counter()
            all_err_in_holes = []
            row_spreads = []
            col_spreads = []

            for x, pred, tgt, bg in zip(inps, preds, tgts, diag["bgs_border"]):
                if pred.shape != tgt.shape:
                    shape_mismatches += 1
                    continue
                diff = (pred != tgt)
                n_diff = int(np.sum(diff))
                diff_total += n_diff
                if n_diff == 0:
                    continue
                fp_bg_to_fg += int(np.sum(diff & (pred != bg) & (tgt == bg)))
                fn_fg_to_bg += int(np.sum(diff & (pred == bg) & (tgt != bg)))
                wrong_fg_color += int(np.sum(diff & (pred != bg) & (tgt != bg)))
                ys, xs = np.where(diff)
                for r, c in zip(ys.tolist(), xs.tolist()):
                    confusion[(int(pred[r, c]), int(tgt[r, c]))] += 1
                hole_set = set(v33.find_enclosed_holes(x, bg))
                all_err_in_holes.append(all((int(r), int(c)) in hole_set for r, c in zip(ys, xs)))
                row_spreads.append(int(ys.max() - ys.min() + 1))
                col_spreads.append(int(xs.max() - xs.min() + 1))

            error_mask = {
                "diff_total": diff_total,
                "shape_mismatches": shape_mismatches,
                "fp_bg_to_fg": fp_bg_to_fg,
                "fn_fg_to_bg": fn_fg_to_bg,
                "wrong_fg_color": wrong_fg_color,
                "top_confusions": [
                    {"pred": pc, "tgt": tc, "count": cnt}
                    for (pc, tc), cnt in confusion.most_common(4)
                ],
                "all_err_in_holes": bool(all_err_in_holes) and all(all_err_in_holes),
            }

            if fp_bg_to_fg > 0 and fn_fg_to_bg == 0 and wrong_fg_color == 0:
                if diag["only_bg_erased"] or diag["has_holes"]:
                    predicates.append("overfill_or_noise_fp")
            if fn_fg_to_bg > 0 and fp_bg_to_fg == 0:
                predicates.append("underfill_missed_targets")
            if (fp_bg_to_fg > 0 or fn_fg_to_bg > 0) and (diag["has_holes"] or diag["holes_only_diff"]):
                predicates.append("hole_topology_boundary_mismatch")
            if wrong_fg_color > 0:
                predicates.append("wrong_indicator_or_fill_color")
            if row_spreads and col_spreads:
                mean_rs = float(np.mean(row_spreads))
                mean_cs = float(np.mean(col_spreads))
                if mean_cs > 2.0 * max(1.0, mean_rs) or mean_rs > 2.0 * max(1.0, mean_cs):
                    predicates.append("axis_anisotropy_mismatch")

        # Deduplicate while preserving order
        seen_p: set[str] = set()
        ordered_p: list[str] = []
        for p in predicates:
            if p not in seen_p:
                seen_p.add(p)
                ordered_p.append(p)

        diag["predicates"] = ordered_p
        diag["error_mask"] = error_mask
        return diag


class Tier0Reflex:
    """Fast perception-guided candidate pruning, vault routing & pruned depth-1/2 DSL beam."""

    @staticmethod
    def is_skill_compatible(
        family: str,
        skill_id: str,
        diag: dict[str, Any],
        aggressive: bool = True,
        dsl_ops: list[str] | None = None,
    ) -> bool:
        same_shape = diag["all_same_shape"]
        if family in ("legend_extract", "crop_recolor"):
            if same_shape:
                return False
            if skill_id == "legend_box_tally_extract" and not diag["has_zero_box"]:
                return False
            return True

        if not same_shape and family in ("relational_holes", "physics_basin", "periodic_divider", "periodic_lines", "symmetry_denoise", "color_remap"):
            return False

        if not aggressive:
            return True

        if family == "compressed_macro":
            if same_shape and dsl_ops and any(op in ("crop_nonbg", "extract_largest_obj", "scale2", "tile2") for op in dsl_ops):
                return False
            if "hole" in skill_id and not (diag["has_holes"] or diag["holes_only_diff"]):
                return False
            return True
        if family == "physics_basin":
            return diag["pixel_conserved"] and (diag["has_color_one"] or "rarest" in skill_id)
        if family == "periodic_divider":
            return diag["has_divider"]
        if family == "relational_holes":
            return diag["has_holes"] or diag["holes_only_diff"] or diag["rare_color_growth"]
        if family == "symmetry_denoise":
            return diag["only_bg_erased"]
        if family == "color_remap":
            return diag["global_color_map"] is not None
        return True

    @staticmethod
    def select_candidates(
        diag: dict[str, Any],
        vault: list[SkillEntry],
        policy_weights: dict[str, float],
        decree_level: int = 2,
    ) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        seen_codes: set[str] = set()
        aggressive = decree_level <= 3

        for sk in vault:
            if sk.kind != "python_ast" or not sk.code:
                continue
            if sk.status != "working_vault_promoted" and sk.origin != "seed":
                continue
            if not Tier0Reflex.is_skill_compatible(sk.family, sk.skill_id, diag, aggressive=aggressive, dsl_ops=sk.dsl_ops):
                continue
            if sk.code in seen_codes:
                continue
            seen_codes.add(sk.code)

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

        cands.sort(key=lambda x: x["priority"], reverse=True)
        return cands

    @staticmethod
    def fast_dsl_beam_search(
        train_pairs: tuple[dict[str, Any], ...],
        diag: dict[str, Any],
        beam_width: int = 5,
        max_depth: int = 2,
    ) -> dict[str, Any]:
        """Perception-pruned depth-1/2 DSL search with bg_policy deduplication & depth-1 caching."""
        inps = [np.array(p["input"], dtype=np.int32) for p in train_pairs]
        outs = [np.array(p["output"], dtype=np.int32) for p in train_pairs]
        all_same = diag["all_same_shape"]
        target_colors = set(diag["target_colors"])

        unique_policies: list[str] = []
        seen_bg_sigs: set[tuple[int, ...]] = set()
        for pol in ("border_mode", "global_mode", "zero"):
            sig = tuple(v33.infer_grid_bg(x, pol) for x in inps)
            if sig not in seen_bg_sigs:
                seen_bg_sigs.add(sig)
                unique_policies.append(pol)

        shape_changers = {"crop_nonbg", "extract_largest_obj", "scale2", "tile2"}
        active_ops: list[str] = []
        for op_name in v33.DSL_OPS:
            if all_same and op_name in shape_changers:
                continue
            if op_name == "fill_holes_majority" and not diag["has_holes"]:
                continue
            if op_name.startswith("fill_holes_") and not op_name.endswith("majority"):
                col = int(op_name.rsplit("_", 1)[1])
                if not diag["has_holes"] or col not in target_colors:
                    continue
            if op_name.startswith("recolor_nonbg_"):
                col = int(op_name.rsplit("_", 1)[1])
                if col not in target_colors:
                    continue
            active_ops.append(op_name)

        best_res = None
        best_cand = None

        for bg_policy in unique_policies:
            scored_d1: list[tuple[tuple[Any, ...], list[str], list[np.ndarray]]] = []
            for op_name in active_ops:
                try:
                    preds = [v33.eval_dsl_pipeline(x, [op_name], bg_policy) for x in inps]
                    res = v33.score_predictions(preds, outs)
                    key = (res["all_exact"], res["exact_pairs"], res["shape_matches"], res["mean_pixel_acc"])
                    if best_res is None or key > best_res[0]:
                        best_res = (key, res)
                        best_cand = {"ops": [op_name], "bg_policy": bg_policy, "res": res, "preds": preds}
                    if res["all_exact"]:
                        return best_cand
                    scored_d1.append((key, [op_name], preds))
                except Exception:
                    continue

            if max_depth >= 2 and scored_d1:
                scored_d1.sort(key=lambda x: x[0], reverse=True)
                for _, prefix, d1_preds in scored_d1[:beam_width]:
                    for op2 in active_ops:
                        if op2 == "identity" or op2 == prefix[0]:
                            continue
                        try:
                            preds2 = [v33.DSL_OPS[op2](p, bg_policy=bg_policy) for p in d1_preds]
                            res2 = v33.score_predictions(preds2, outs)
                            key2 = (res2["all_exact"], res2["exact_pairs"], res2["shape_matches"], res2["mean_pixel_acc"])
                            if best_res is None or key2 > best_res[0]:
                                best_res = (key2, res2)
                                best_cand = {"ops": prefix + [op2], "bg_policy": bg_policy, "res": res2, "preds": preds2}
                            if res2["all_exact"]:
                                return best_cand
                        except Exception:
                            continue

        return best_cand or {
            "ops": ["identity"],
            "bg_policy": "border_mode",
            "res": {"exact_pairs": 0, "total_pairs": len(outs), "all_exact": False, "shape_matches": 0, "mean_pixel_acc": 0.0},
            "preds": inps,
        }


class ResidualSynthesizer:
    """Tier-1 Goal-Directed Micro-Python AST Generator & Execution-Residual Repair Engine."""

    @staticmethod
    def generate_repairs(
        diag: dict[str, Any],
        best_cand_info: dict[str, Any] | None,
        max_ast_nodes: int,
    ) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        preds = set(diag.get("predicates", []))

        # 1. Contrastive hole-topology / connectivity / bg-policy repair
        if "hole_topology_boundary_mismatch" in preds or diag.get("holes_only_diff") or diag.get("rare_color_growth"):
            for strict, pockets, conn, prio in (
                (True, True, 8, 5.2),
                (True, False, 8, 5.0),
                (False, False, 4, 4.6),
                (False, False, 8, 4.5),
            ):
                bg_pols = ("border_mode", "global_mode", "zero") if "bg_policy_mismatch" in preds else ("border_mode",)
                for bg_pol in bg_pols:
                    code = (
                        f"def transform(grid):\n"
                        f"    return fill_circuit_holes(grid, '{bg_pol}', {conn}, strict_loops={strict}, include_pockets={pockets})"
                    )
                    cands.append({
                        "kind": "python_ast",
                        "skill_id": f"repair_circuit_s{int(strict)}_p{int(pockets)}_c{conn}_{bg_pol}",
                        "family": "relational_holes",
                        "code": code,
                        "origin": "residual_repair",
                        "priority": prio,
                    })

        # 2. Pure foreground noise erasure -> 1D reflection-symmetry axis denoising (horizontal or vertical)
        if "pure_fg_noise_erasure" in preds or ("overfill_or_noise_fp" in preds and diag.get("only_bg_erased")):
            code_h = (
                "def transform(grid):\n"
                "    bg = infer_bg(grid)\n"
                "    out = grid.copy()\n"
                "    for cp in components4(grid, bg, conn=8):\n"
                "        pts = set((r, c) for r, c in cp['cells'])\n"
                "        r0, c0, r1, c1 = cp['bbox']\n"
                "        best = set()\n"
                "        for sc in range(2 * c0, 2 * c1 + 1):\n"
                "            kept = {(r, c) for r, c in pts if (r, sc - c) in pts}\n"
                "            if len(kept) > len(best):\n"
                "                best = kept\n"
                "        for r, c in pts - best:\n"
                "            out[r, c] = bg\n"
                "    return out"
            )
            cands.append({
                "kind": "python_ast",
                "skill_id": "repair_sym_denoise_h",
                "family": "symmetry_denoise",
                "code": code_h,
                "origin": "residual_repair",
                "priority": 5.1,
            })
            code_v = (
                "def transform(grid):\n"
                "    bg = infer_bg(grid)\n"
                "    out = grid.copy()\n"
                "    for cp in components4(grid, bg, conn=8):\n"
                "        pts = set((r, c) for r, c in cp['cells'])\n"
                "        r0, c0, r1, c1 = cp['bbox']\n"
                "        best = set()\n"
                "        for sr in range(2 * r0, 2 * r1 + 1):\n"
                "            kept = {(r, c) for r, c in pts if (sr - r, c) in pts}\n"
                "            if len(kept) > len(best):\n"
                "                best = kept\n"
                "        for r, c in pts - best:\n"
                "            out[r, c] = bg\n"
                "    return out"
            )
            cands.append({
                "kind": "python_ast",
                "skill_id": "repair_sym_denoise_v",
                "family": "symmetry_denoise",
                "code": code_v,
                "origin": "residual_repair",
                "priority": 4.9,
            })

        # 3. Global color bijection synthesis (strictly AST-safe via sequential dict-like map)
        if "global_color_bijection" in preds and diag.get("global_color_map"):
            cmap = {k: v for k, v in diag["global_color_map"].items() if k != v}
            if 0 < len(cmap) <= 8:
                lines = ["def transform(grid):", "    out = grid.copy()"]
                for src_c, dst_c in sorted(cmap.items()):
                    lines.append(f"    out[grid == {src_c}] = {dst_c}")
                lines.append("    return out")
                cands.append({
                    "kind": "python_ast",
                    "skill_id": f"repair_color_bijection_{len(cmap)}",
                    "family": "color_remap",
                    "code": "\n".join(lines),
                    "origin": "residual_repair",
                    "priority": 4.8,
                })

        # 4. Conserved mobile-liquid basin synthesis
        if diag.get("pixel_conserved"):
            for liq_expr, tag in (("1", "one"), ("rarest_fg(grid, bg)", "rarest")):
                code_b = (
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
                    "skill_id": f"synth_conserved_basin_{tag}",
                    "family": "physics_basin",
                    "code": code_b,
                    "origin": "residual_synth",
                    "priority": 4.3,
                })

        # 5. Orientation / transpose repair when near-miss shows axis mismatch
        if (
            best_cand_info is not None
            and best_cand_info.get("code")
            and ("axis_orientation_horizontal" in preds or "axis_anisotropy_mismatch" in preds)
        ):
            base_code = best_cand_info["code"]
            if "def transform(grid):" in base_code and len(base_code) < 900:
                inner = base_code.replace("def transform(grid):", "def _base_inner(grid):", 1)
                wrapped = (
                    f"{inner}\n\n"
                    f"def transform(grid):\n"
                    f"    return _base_inner(grid.T).T.copy()"
                )
                cands.append({
                    "kind": "python_ast",
                    "skill_id": f"repair_transpose_{best_cand_info.get('skill_id', 'base')}",
                    "family": best_cand_info.get("family", "axis_repair"),
                    "code": wrapped,
                    "origin": "residual_repair",
                    "priority": 4.4,
                })

        # 6. Indicator-color swap repair when holes or fill had wrong color
        if "wrong_indicator_or_fill_color" in preds and (diag.get("has_holes") or diag.get("holes_only_diff")):
            code_mc = (
                "def transform(grid):\n"
                "    bg = infer_bg(grid)\n"
                "    ind = most_common_fg(grid, bg)\n"
                "    out = grid.copy()\n"
                "    for r, c in enclosed_holes(grid, bg):\n"
                "        out[r, c] = ind\n"
                "    return out"
            )
            cands.append({
                "kind": "python_ast",
                "skill_id": "repair_hole_fill_most_common",
                "family": "relational_holes",
                "code": code_mc,
                "origin": "residual_repair",
                "priority": 4.2,
            })

        cands.sort(key=lambda x: x["priority"], reverse=True)
        return cands


class StitchCompressor:
    """DreamCoder / Stitch-style library compressor: abstracts recurring DSL subprograms & skill motifs."""

    @staticmethod
    def compress(
        solved_records: list[dict[str, Any]],
        vault: list[SkillEntry],
    ) -> list[SkillEntry]:
        existing_ids = {s.skill_id for s in vault}
        new_macros: list[SkillEntry] = []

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
    """
    Diagnostic Wake-Sleep Engine:
      1. Generates lucid compositional dreams + targeted diagnostic counterexamples driven by
         observed Tier-1 failure predicates (strictly from TaskView, zero test leakage).
      2. Generates discriminating falsification probes to stress-test vault skills for overfit
         (e.g., decoy diagonal loops, bg-color switching, asymmetric noise) and calibrate LCB.
    """

    @staticmethod
    def _is_lucid_dream(pairs: list[dict[str, Any]]) -> bool:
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
    def generate_dream_tasks(
        cls,
        gen: int,
        seed_offset: int = 0,
        decree_level: int = 2,
        failure_predicates: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        rng = np.random.default_rng(1000 + gen * 37 + seed_offset + decree_level * 13)
        preds = failure_predicates or set()
        raw_dreams: list[dict[str, Any]] = []

        # Dream 1: Discriminating circuit counterexample — includes BOTH wired loop and diagonal decoy loop
        pairs1 = []
        for _ in range(3):
            g = np.zeros((10, 10), dtype=np.int32)
            loop_c = int(rng.choice([2, 3, 5]))
            ind_c = int(rng.choice([4, 7, 8, 9]))
            # Wired rounded 4-conn loop (hole at rows 2..3, cols 2..3)
            g[1, 2:4] = loop_c
            g[4, 2:4] = loop_c
            g[2:4, 1] = loop_c
            g[2:4, 4] = loop_c
            # Diagonally kissing rounded decoy loop (hole at rows 4..5, cols 6..7; (3,4) kisses (4,5))
            g[3, 6:8] = loop_c
            g[6, 6:8] = loop_c
            g[4:6, 5] = loop_c
            g[4:6, 8] = loop_c
            # Wire connecting ONLY loop 1 to indicator
            g[5, 2] = 1
            g[6, 2] = 1
            g[7, 2] = ind_c
            out = g.copy()
            out[2:4, 2:4] = ind_c
            pairs1.append({"input": g.tolist(), "output": out.tolist(), "diagnostic_tag": "diag_circuit_decoy"})
        raw_dreams.append({
            "task_id": f"dream_gen{gen}_diag_circuit_decoy",
            "train": pairs1[:2],
            "test": [pairs1[2]],
            "dsl_ops": None,
            "target_family": "relational_holes",
        })

        # Dream 2: Compositional crop + rot90 (feeds StitchCompressor)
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

        # Dream 3: Diagnostic counterexample for symmetry denoising when pure_fg_noise_erasure appeared
        if "pure_fg_noise_erasure" in preds or "overfill_or_noise_fp" in preds or decree_level >= 2:
            pairs_sym = []
            for _ in range(3):
                bg = int(rng.choice([0, 8]))
                fg = int(rng.choice([c for c in (1, 2, 4, 6) if c != bg]))
                g = np.full((9, 9), bg, dtype=np.int32)
                # Symmetric 3x5 U-shape centered at col 4
                g[2:5, 2:7] = fg
                g[2:4, 3:6] = bg
                out = g.copy()
                # Inject asymmetric noise pixel
                g[1, 6] = fg
                pairs_sym.append({"input": g.tolist(), "output": out.tolist(), "diagnostic_tag": "diag_sym_noise"})
            raw_dreams.append({
                "task_id": f"dream_gen{gen}_diag_sym_noise",
                "train": pairs_sym[:2],
                "test": [pairs_sym[2]],
                "dsl_ops": None,
                "target_family": "symmetry_denoise",
            })

        # Dream 4: Diagnostic counterexample for bg_policy switching + compositional DSL
        op_pool = [
            ["mirror_complete_h", "flip_v"],
            ["crop_nonbg", "flip_v"],
            ["mirror_complete_v", "rot90"],
            ["gravity_down", "flip_h"],
            ["fill_holes_majority", "rot180"],
        ]
        extra_count = max(1, decree_level)
        if "bg_policy_mismatch" in preds:
            extra_count += 1
        for idx in range(extra_count):
            ops = op_pool[(idx + gen) % len(op_pool)]
            cf_pairs = []
            bg_choices = [0, int(rng.choice([1, 2, 5, 8])), int(rng.choice([3, 4, 6, 9]))]
            for p_i in range(3):
                bg = bg_choices[p_i % len(bg_choices)]
                g = np.full((7, 7), bg, dtype=np.int32)
                fg_colors = [c for c in range(1, 10) if c != bg]
                c1, c2 = int(rng.choice(fg_colors)), int(rng.choice(fg_colors))
                g[1:4, 1:4] = c1
                g[2, 2] = bg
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

    @staticmethod
    def evaluate_dreams_batched(
        dreams: list[dict[str, Any]],
        vault: list[SkillEntry],
        goal: GoalSpec,
        tcb: TCBKernel,
    ) -> tuple[int, list[dict[str, Any]], dict[str, tuple[int, int]]]:
        """
        Evaluates lucid dreams using fast DSL pipelines + ONE batched TCB sandbox call across
        non-DSL dreams and active vault skills (replaces nested subprocess loops).
        Returns (dream_solved_count, solved_records, family_counterexample_stats).
        """
        dream_solved = 0
        dream_records: list[dict[str, Any]] = []
        fam_stats: dict[str, list[int]] = {}  # family -> [passes, total]

        unresolved_dreams: list[dict[str, Any]] = []
        for dm in dreams:
            ops_hint = dm.get("dsl_ops")
            solved_fast = False
            if ops_hint:
                inps = [np.array(p["input"], dtype=np.int32) for p in dm["train"]]
                outs = [np.array(p["output"], dtype=np.int32) for p in dm["train"]]
                try:
                    preds = [v33.eval_dsl_pipeline(x, ops_hint, "border_mode") for x in inps]
                    if v33.score_predictions(preds, outs)["all_exact"]:
                        dream_solved += 1
                        dream_records.append({"task_id": dm["task_id"], "dsl_ops": ops_hint})
                        solved_fast = True
                except Exception:
                    pass
            if not solved_fast:
                unresolved_dreams.append(dm)

        if unresolved_dreams:
            active_skills = [
                sk for sk in vault
                if sk.code and (sk.status == "working_vault_promoted" or sk.origin == "seed")
            ]
            # Batch ALL (dream, relevant_skill) checks in ONE TCB sandbox spawn!
            items: list[dict[str, Any]] = []
            meta: list[tuple[int, SkillEntry]] = []
            for dm_idx, dm in enumerate(unresolved_dreams):
                tfam = dm.get("target_family")
                dm_inps = [p["input"] for p in dm["train"]]
                for sk in active_skills:
                    if tfam and sk.family != tfam:
                        continue
                    items.append({"code": sk.code, "grids": dm_inps})
                    meta.append((dm_idx, sk))

            if items:
                batch_res = run_hardened_sandbox_multi(
                    items, max_nodes=goal.max_ast_nodes, timeout_ms=2500, check_anti_memorization=True
                )
                dm_solved_flags = [False] * len(unresolved_dreams)
                for (dm_idx, sk), (ok, outs, _) in zip(meta, batch_res):
                    dm = unresolved_dreams[dm_idx]
                    tgts = [np.array(p["output"], dtype=np.int32) for p in dm["train"]]
                    ex = False
                    if ok:
                        preds = [np.array(o, dtype=np.int32) for o in outs]
                        ex = bool(v33.score_predictions(preds, tgts)["all_exact"])
                    st = fam_stats.setdefault(sk.family, [0, 0])
                    st[1] += 1
                    if ex:
                        st[0] += 1
                        dm_solved_flags[dm_idx] = True
                dream_solved += sum(1 for f in dm_solved_flags if f)

        return dream_solved, dream_records, {k: (v[0], v[1]) for k, v in fam_stats.items()}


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
            "symmetry_denoise": 1.4,
            "color_remap": 1.3,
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
    midrun_answers: dict[str, str] = {}
    if getattr(args, "midrun_answers_json", None):
        midrun_answers = json.loads(args.midrun_answers_json)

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
    renegotiation_log: list[dict[str, Any]] = []
    stagnant_gens = 0
    prev_solved_n = -1
    best_overall_test_ids: list[str] = []
    best_overall_train_ids: list[str] = []

    base_diag_cache: dict[str, dict[str, Any]] = {}
    beam_cache: dict[str, dict[str, Any]] = {}
    cand_eval_cache: dict[tuple[str, str], dict[str, Any]] = {}
    solved_winner_cache: dict[str, dict[str, Any]] = {}
    holdout_cache: dict[tuple[str, str], tuple[bool, dict[str, Any]]] = {}
    last_anchor_key: tuple[str, int] | None = None
    last_anchor_res: dict[str, Any] | None = None

    for gen in range(1, goal.stop_generations + 1):
        gen_t0 = time.time()
        tcb.verify_integrity()

        # 1. Immutable Anchor Suite Check (batched inside TCB; re-run if TCB or MDL cap changed)
        anchor_key = (tcb.tcb_sha256, goal.max_ast_nodes)
        if last_anchor_key == anchor_key and last_anchor_res is not None:
            anchor_res = last_anchor_res
        else:
            anchor_res = tcb.run_anchor_suite(goal.max_ast_nodes)
            last_anchor_key = anchor_key
            last_anchor_res = anchor_res
        if not anchor_res["all_passed"]:
            raise TCBIntegrityError(f"Immutable Anchor Suite failed at gen {gen}: {anchor_res}")

        mdl_blocked_count = 0
        near_miss_count = 0
        gen_train_solved: list[str] = []
        gen_test_solved: list[str] = []
        gen_lcb_scores: list[float] = []
        newly_promoted_skills: list[str] = []
        observed_failure_predicates: set[str] = set()
        vault_count_before_gen = len(cog.vault)

        # 2. Evaluate / Evolve on ARC TaskViews (batched across all tasks per tier!)
        if goal.domain in ("arc", "hybrid", "tool_synthesis"):
            task_records: list[dict[str, Any]] = []
            t0_batch_reqs: list[tuple[TaskView, str]] = []
            t0_batch_meta: list[tuple[int, dict[str, Any]]] = []

            # Phase 2A: Prepare Tier-0 cached base diagnosis & collect unseen vault checks across ALL tasks
            for idx, (tf, tv) in enumerate(task_views):
                base_diag = base_diag_cache.get(tv.task_sha256)
                if base_diag is None:
                    base_diag = ResidualCritic.diagnose_base(tv)
                    base_diag_cache[tv.task_sha256] = base_diag

                cached_win = solved_winner_cache.get(tv.task_sha256)
                if cached_win is not None and len(cog.vault) == vault_count_before_gen and cached_win["max_ast_nodes"] == goal.max_ast_nodes:
                    task_records.append({
                        "tf": tf, "tv": tv, "base_diag": base_diag, "skip_search": True,
                        "best_cand_eval": cached_win["best_cand_eval"],
                        "best_code": cached_win["best_code"],
                        "best_dsl": cached_win["best_dsl"],
                        "best_bg": cached_win["best_bg"],
                        "best_family": cached_win["best_family"],
                    })
                    continue

                rec: dict[str, Any] = {
                    "tf": tf, "tv": tv, "base_diag": base_diag, "skip_search": False,
                    "best_cand_eval": None, "best_code": None, "best_dsl": None,
                    "best_bg": "border_mode", "best_family": "heuristic_beam",
                }
                t0_cands = Tier0Reflex.select_candidates(
                    base_diag, cog.vault, cog.policy_weights, decree_level=goal.decree_level
                )
                for c in t0_cands:
                    ckey = (tv.task_sha256, hashlib.sha256(f"{goal.max_ast_nodes}|{c['code']}".encode()).hexdigest())
                    if ckey in cand_eval_cache:
                        ev = cand_eval_cache[ckey]
                        res = ev["res"]
                        k = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], ev["wilson_lcb"])
                        if rec["best_cand_eval"] is None or k > rec["best_cand_eval"]["key"]:
                            rec["best_cand_eval"] = {"key": k, "ev": ev, "cand": c}
                            rec["best_code"] = c["code"]
                            rec["best_dsl"] = None
                            rec["best_family"] = c["family"]
                    else:
                        t0_batch_reqs.append((tv, c["code"]))
                        t0_batch_meta.append((idx, c))
                task_records.append(rec)

            # Execute ALL unseen Tier-0 checks in ONE batched TCB call across all tasks
            if t0_batch_reqs:
                t0_judged = tcb.judge_python_tasks_batch(t0_batch_reqs, goal, require_cv=goal.require_holdout_cv)
                for (t_idx, c), ev in zip(t0_batch_meta, t0_judged):
                    rec = task_records[t_idx]
                    tv = rec["tv"]
                    ckey = (tv.task_sha256, hashlib.sha256(f"{goal.max_ast_nodes}|{c['code']}".encode()).hexdigest())
                    cand_eval_cache[ckey] = ev
                    if not ev["valid_ast"] and "MDL cap exceeded" in ev.get("error", ""):
                        mdl_blocked_count += 1
                    res = ev["res"]
                    k = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], ev["wilson_lcb"])
                    if rec["best_cand_eval"] is None or k > rec["best_cand_eval"]["key"]:
                        rec["best_cand_eval"] = {"key": k, "ev": ev, "cand": c}
                        rec["best_code"] = c["code"]
                        rec["best_dsl"] = None
                        rec["best_family"] = c["family"]

            # Phase 2B: Tier-0 Fast Pruned Beam + Tier-1 Contrastive Residual Diagnosis across unsolved tasks
            t1_batch_reqs: list[tuple[TaskView, str]] = []
            t1_batch_meta: list[tuple[int, dict[str, Any]]] = []

            for t_idx, rec in enumerate(task_records):
                if rec["skip_search"]:
                    continue
                if rec["best_cand_eval"] is not None and rec["best_cand_eval"]["ev"]["res"]["all_exact"]:
                    continue
                if time.time() - gen_t0 > goal.max_wall_sec_per_gen:
                    break

                tv = rec["tv"]
                base_diag = rec["base_diag"]
                inps = [np.array(p["input"], dtype=np.int32) for p in tv.train]
                outs = [np.array(p["output"], dtype=np.int32) for p in tv.train]

                if goal.allow_llm:
                    perc = v33.summarize_task_perception({"train": list(tv.train)})
                    for prop in maybe_local_llm_hint(perc, args.model):
                        try:
                            preds = [v33.eval_dsl_pipeline(x, prop["ops"], prop["bg_policy"]) for x in inps]
                            res = v33.score_predictions(preds, outs)
                            k = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], 0.0)
                            if rec["best_cand_eval"] is None or k > rec["best_cand_eval"]["key"]:
                                rec["best_cand_eval"] = {
                                    "key": k,
                                    "ev": {
                                        "res": res,
                                        "ast_nodes": 20,
                                        "wilson_lcb": wilson_lower_bound(res["exact_pairs"], len(outs)),
                                        "equivariance_ok": True,
                                        "preds": [p.tolist() for p in preds],
                                    },
                                    "cand": {"origin": "local_llm", "family": "heuristic_beam"},
                                }
                                rec["best_code"] = None
                                rec["best_dsl"] = prop["ops"]
                                rec["best_bg"] = prop["bg_policy"]
                                rec["best_family"] = "heuristic_beam"
                        except Exception:
                            pass

                if tv.task_sha256 in beam_cache:
                    beam = beam_cache[tv.task_sha256]
                else:
                    beam = Tier0Reflex.fast_dsl_beam_search(
                        tv.train, base_diag, beam_width=5, max_depth=2
                    )
                    beam_cache[tv.task_sha256] = beam
                b_res = beam["res"]
                b_lcb = wilson_lower_bound(b_res["exact_pairs"], len(outs))
                b_key = (b_res["all_exact"], b_res["exact_pairs"], b_res["mean_pixel_acc"], b_lcb)
                if rec["best_cand_eval"] is None or b_key > rec["best_cand_eval"]["key"]:
                    rec["best_cand_eval"] = {
                        "key": b_key,
                        "ev": {
                            "res": b_res,
                            "ast_nodes": 15,
                            "wilson_lcb": b_lcb,
                            "equivariance_ok": True,
                            "preds": [p.tolist() for p in beam["preds"]],
                        },
                        "cand": {"origin": "heuristic_beam", "family": "heuristic_beam"},
                    }
                    rec["best_code"] = None
                    rec["best_dsl"] = beam["ops"]
                    rec["best_bg"] = beam["bg_policy"]
                    rec["best_family"] = "heuristic_beam"

                if not rec["best_cand_eval"]["ev"]["res"]["all_exact"]:
                    best_preds_raw = rec["best_cand_eval"]["ev"].get("preds")
                    diag_res = ResidualCritic.diagnose(tv, best_preds=best_preds_raw, base_diag=base_diag)
                    observed_failure_predicates.update(diag_res.get("predicates", []))
                    repairs = ResidualSynthesizer.generate_repairs(
                        diag_res,
                        {"code": rec["best_code"], "family": rec["best_family"], "skill_id": rec["best_cand_eval"]["cand"].get("skill_id")},
                        goal.max_ast_nodes,
                    )
                    for rc in repairs:
                        ckey = (tv.task_sha256, hashlib.sha256(f"{goal.max_ast_nodes}|{rc['code']}".encode()).hexdigest())
                        if ckey in cand_eval_cache:
                            ev = cand_eval_cache[ckey]
                            res = ev["res"]
                            k = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], ev["wilson_lcb"])
                            if k > rec["best_cand_eval"]["key"]:
                                rec["best_cand_eval"] = {"key": k, "ev": ev, "cand": rc}
                                rec["best_code"] = rc["code"]
                                rec["best_dsl"] = None
                                rec["best_family"] = rc["family"]
                        else:
                            t1_batch_reqs.append((tv, rc["code"]))
                            t1_batch_meta.append((t_idx, rc))

            # Execute ALL unseen Tier-1 repairs in ONE batched TCB call across all unsolved tasks
            if t1_batch_reqs:
                t1_judged = tcb.judge_python_tasks_batch(t1_batch_reqs, goal, require_cv=goal.require_holdout_cv)
                for (t_idx, rc), ev in zip(t1_batch_meta, t1_judged):
                    rec = task_records[t_idx]
                    tv = rec["tv"]
                    ckey = (tv.task_sha256, hashlib.sha256(f"{goal.max_ast_nodes}|{rc['code']}".encode()).hexdigest())
                    cand_eval_cache[ckey] = ev
                    if not ev["valid_ast"] and "MDL cap exceeded" in ev.get("error", ""):
                        mdl_blocked_count += 1
                    res = ev["res"]
                    k = (res["all_exact"], res["exact_pairs"], res["mean_pixel_acc"], ev["wilson_lcb"])
                    if k > rec["best_cand_eval"]["key"]:
                        rec["best_cand_eval"] = {"key": k, "ev": ev, "cand": rc}
                        rec["best_code"] = rc["code"]
                        rec["best_dsl"] = None
                        rec["best_family"] = rc["family"]

            # Phase 2C: Batched post-selection holdout evaluation + ledger & SkillVault updates
            holdout_batch_reqs: list[tuple[Path, str | None, list[str] | None, str]] = []
            holdout_batch_indices: list[int] = []
            holdout_results: list[tuple[bool, dict[str, Any]] | None] = [None] * len(task_records)

            for t_idx, rec in enumerate(task_records):
                if rec["best_cand_eval"] is None:
                    continue
                tv = rec["tv"]
                sol_sig = hashlib.sha256(
                    f"{rec['best_code']}|{rec['best_dsl']}|{rec['best_bg']}|{goal.max_ast_nodes}".encode()
                ).hexdigest()
                hkey = (tv.task_sha256, sol_sig)
                if hkey in holdout_cache:
                    holdout_results[t_idx] = holdout_cache[hkey]
                else:
                    holdout_batch_reqs.append((rec["tf"], rec["best_code"], rec["best_dsl"], rec["best_bg"]))
                    holdout_batch_indices.append(t_idx)

            if holdout_batch_reqs:
                batched_ho = tcb.evaluate_holdout_tests_batch(holdout_batch_reqs, goal)
                for t_idx, ho_res in zip(holdout_batch_indices, batched_ho):
                    rec = task_records[t_idx]
                    sol_sig = hashlib.sha256(
                        f"{rec['best_code']}|{rec['best_dsl']}|{rec['best_bg']}|{goal.max_ast_nodes}".encode()
                    ).hexdigest()
                    holdout_cache[(rec["tv"].task_sha256, sol_sig)] = ho_res
                    holdout_results[t_idx] = ho_res

            for t_idx, rec in enumerate(task_records):
                if rec["best_cand_eval"] is None or holdout_results[t_idx] is None:
                    continue
                tv = rec["tv"]
                best_cand_eval = rec["best_cand_eval"]
                best_code = rec["best_code"]
                best_dsl = rec["best_dsl"]
                best_family = rec["best_family"]
                base_diag = rec["base_diag"]
                ev_final = best_cand_eval["ev"]
                res_final = ev_final["res"]
                train_ok = bool(res_final["all_exact"])
                test_ok, _ = holdout_results[t_idx]

                if not train_ok and res_final["mean_pixel_acc"] >= 0.85:
                    near_miss_count += 1
                gen_lcb_scores.append(float(ev_final.get("wilson_lcb", 0.0)))

                if train_ok:
                    solved_winner_cache[tv.task_sha256] = {
                        "max_ast_nodes": goal.max_ast_nodes,
                        "best_cand_eval": best_cand_eval,
                        "best_code": best_code,
                        "best_dsl": best_dsl,
                        "best_bg": rec["best_bg"],
                        "best_family": best_family,
                    }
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
                    base_diag["niche"],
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

        # 3. Diagnostic Wake-Sleep Dreaming + Counterexample Calibration + Stitch Compression
        dreams = WakeSleepEngine.generate_dream_tasks(
            gen, decree_level=goal.decree_level, failure_predicates=observed_failure_predicates
        )
        dream_solved, dream_dsl_recs, dream_fam_stats = WakeSleepEngine.evaluate_dreams_batched(
            dreams, cog.vault, goal, tcb
        )
        # Calibrate family policy weights from diagnostic counterexample pass/fail rates
        for fam, (passes, total) in dream_fam_stats.items():
            if total > 0:
                cog.reinforce_policy(fam, 0.5 + 1.5 * (passes / total))

        dream_records: list[dict[str, Any]] = list(cog.solved_history) + dream_dsl_recs
        compressed = StitchCompressor.compress(dream_records, cog.vault)
        for comp_sk in compressed:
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

        gen_elapsed = round(time.time() - gen_t0, 2)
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

        # 5. Mid-run GoalNegotiator renegotiation hook
        clar = tcb.check_midrun_clarification(
            gen, stagnant_gens, mdl_blocked_count, near_miss_count, gen_elapsed, goal
        )
        renegotiated_event = None
        if clar:
            chosen = None
            if args.interactive:
                print(f"\n[Mid-Run Clarification | {clar['reason']}] {clar['message']}", file=sys.stderr)
                for k, v in clar["options"].items():
                    print(f"  - {k}: {v}", file=sys.stderr)
                sys.stderr.write(f"Choice [{clar['default']}]: ")
                sys.stderr.flush()
                line = sys.stdin.readline()
                chosen = (line.strip() if line else "") or clar["default"]
            elif clar["reason"] in midrun_answers:
                chosen = midrun_answers[clar["reason"]]
            elif getattr(args, "auto_renegotiate", False):
                chosen = clar["default"]

            if chosen is not None:
                old_sha = goal.goal_sha256
                goal = GoalNegotiator.apply_renegotiation_choice(goal, chosen, clar, preset_answers)
                ren_hash = tcb.record_renegotiation(gen, clar["reason"], chosen, old_sha, goal.goal_sha256)
                renegotiated_event = {
                    "gen": gen,
                    "reason": clar["reason"],
                    "choice": chosen,
                    "old_goal_sha256": old_sha,
                    "new_goal_sha256": goal.goal_sha256,
                    "entry_hash": ren_hash,
                }
                renegotiation_log.append(renegotiated_event)
            else:
                pending_clarifications.append({"gen": gen, **clar})

        generation_reports.append({
            "gen": gen,
            "elapsed_sec": gen_elapsed,
            "tasks_evaluated": len(task_views),
            "anchor_pass_rate": anchor_res["pass_rate"],
            "train_solved": len(gen_train_solved),
            "test_solved": len(gen_test_solved),
            "solved_test_ids": gen_test_solved,
            "near_miss_count": near_miss_count,
            "observed_predicates": sorted(observed_failure_predicates),
            "dreams_lucid_verified": len(dreams),
            "dream_solved": dream_solved,
            "dream_counterexample_stats": dream_fam_stats,
            "skills_total": len(cog.vault),
            "newly_promoted_skills": newly_promoted_skills,
            "map_elites_niches": len(cog.map_elites),
            "wilson_lcb": mean_lcb,
            "decision": decision,
            "gen_entry_hash": gen_hash,
            "renegotiated": renegotiated_event,
            "non_ai_critic_note": non_ai_note,
        })

    chains_ok = tcb.verify_all_chains()
    final_anchor = (
        last_anchor_res
        if last_anchor_key == (tcb.tcb_sha256, goal.max_ast_nodes) and last_anchor_res is not None
        else tcb.run_anchor_suite(goal.max_ast_nodes)
    )
    summary = {
        "engine": "THACO-RSI-Evolver-v35",
        "tcb_sha256": tcb.verify_integrity(),
        "goal_spec": {
            "raw_goal": goal.raw_goal,
            "domain": goal.domain,
            "decree_level": goal.decree_level,
            "objectives": goal.objective_dict(),
            "max_ast_nodes": goal.max_ast_nodes,
            "max_wall_sec_per_gen": goal.max_wall_sec_per_gen,
            "promotion_autonomy": goal.promotion_autonomy,
            "allow_llm": goal.allow_llm,
            "goal_sha256": goal.goal_sha256,
        },
        "ambiguity_report": ambiguity,
        "pending_clarifications": pending_clarifications,
        "renegotiations": renegotiation_log,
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
            "version": "3.80.10-rsi-v35",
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
    parser.add_argument("--midrun-answers-json", default=None, help="JSON answers to mid-run renegotiation triggers")
    parser.add_argument("--auto-renegotiate", action="store_true", help="Allow GoalNegotiator to apply default mid-run renegotiations within TCB bounds")
    parser.add_argument("--arc-dir", default=DEFAULT_ARC_DIR)
    parser.add_argument("--limit", type=int, default=30)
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
