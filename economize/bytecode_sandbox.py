"""
bytecode_sandbox.py — Sub-millisecond filename-filtered Python behavioral sandbox & audit guard.

Contains two zero-dependency ML evaluation & candidate-verification primitives:
  1. `probe_python_function`: Executes generated Python code against 5 type-inferred boundary probes
     inside an AST-checked, stdlib-whitelisted namespace under a filename-filtered (`<sandbox_candidate>`)
     `sys.settrace` step-budget guard (~0.6 ms total; catches infinite loops without falsely counting
     frames inside `collections`, `heapq`, `bisect`, or `itertools`).
  2. `install_benchmark_isolation_guard`: Process-level `sys.addaudithook` lock that physically blocks
     outbound socket calls, teacher `.gguf` files, and sealed benchmark answer keys during evaluation.
"""
from __future__ import annotations

import ast
import bisect
import copy
import functools
import heapq
import itertools
import math
import os
import re
import sys
import typing
from collections import Counter, defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any

_SANDBOX_FILENAME = "<sandbox_candidate>"

_ALLOWED_STDLIB_MODULES = {
    "math": math,
    "heapq": heapq,
    "bisect": bisect,
    "collections": sys.modules["collections"],
    "itertools": itertools,
    "functools": functools,
    "typing": typing,
}

_ISOLATION_STATE = {
    "installed": False,
    "block_gguf": False,
    "block_network": False,
    "forbidden_names": set(),
    "blocked_attempts": 0,
    "gguf_reads_during_eval": 0,
}


def install_benchmark_isolation_guard(
    block_gguf: bool = True,
    block_network: bool = True,
    forbidden_names: tuple[str, ...] = (),
) -> None:
    """
    Install/update a Python `sys.addaudithook` runtime lock guaranteeing:
      - Zero outbound network sockets (`socket.connect`, `socket.getaddrinfo`, etc.)
      - Zero `.gguf` teacher weight file access when `block_gguf=True`
      - Zero read access to sealed answer-key filenames in `forbidden_names`
    """
    _ISOLATION_STATE["block_gguf"] = bool(block_gguf)
    _ISOLATION_STATE["block_network"] = bool(block_network)
    _ISOLATION_STATE["forbidden_names"] |= {n.lower() for n in forbidden_names}
    if _ISOLATION_STATE["installed"]:
        return

    def _audit_hook(event: str, args: Any) -> None:
        if _ISOLATION_STATE["block_network"] and event in (
            "socket.connect",
            "socket.sendto",
            "socket.getaddrinfo",
            "socket.sendmsg",
        ):
            _ISOLATION_STATE["blocked_attempts"] += 1
            raise PermissionError(f"Isolation guard blocked network event: {event}")
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            raw = os.fsdecode(args[0])
            p = Path(raw)
            name_low = p.name.lower()
            if name_low in _ISOLATION_STATE["forbidden_names"]:
                _ISOLATION_STATE["blocked_attempts"] += 1
                raise PermissionError(f"Isolation guard blocked forbidden file: {raw}")
            if _ISOLATION_STATE["block_gguf"] and p.suffix.lower() == ".gguf":
                _ISOLATION_STATE["blocked_attempts"] += 1
                _ISOLATION_STATE["gguf_reads_during_eval"] += 1
                raise PermissionError(f"Isolation guard blocked .gguf weight access: {raw}")

    sys.addaudithook(_audit_hook)
    _ISOLATION_STATE["installed"] = True


def get_isolation_status() -> dict[str, Any]:
    """Return current audit-hook block counters and configuration."""
    st = dict(_ISOLATION_STATE)
    st["forbidden_names"] = sorted(_ISOLATION_STATE["forbidden_names"])
    return st


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    top = name.split(".")[0]
    if top in _ALLOWED_STDLIB_MODULES:
        return _ALLOWED_STDLIB_MODULES[top]
    raise ImportError(f"Blocked import in sandbox: {name}")


def extract_python_code_block(text: str) -> str:
    """Extract fenced ```python ... ``` code or top-level function definitions from model text."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    lines = text.splitlines()
    out = []
    in_fn = False
    for ln in lines:
        if ln.lstrip().startswith(("def ", "import ", "from ", "class ")):
            in_fn = True
        if in_fn:
            out.append(ln)
    return "\n".join(out).strip()


def _synth_probe_arg(ann_str: str, arg_name: str, variant: int) -> Any:
    a = ann_str.lower().replace(" ", "")
    nm = arg_name.lower()

    if "list[list[int]]" in a or nm in ("grid", "matrix", "edges", "intervals", "flights", "prereqs", "pairs"):
        if nm in ("grid", "matrix"):
            return [
                [[0]],
                [[0, 1], [1, 0]],
                [[0, 0, 0], [1, 1, 0], [0, 0, 0]],
                [[1, 0], [0, 0]],
                [[0, 0], [0, 0]],
            ][variant % 5]
        if nm in ("intervals", "ranges", "segments"):
            return [
                [[1, 3], [2, 6], [8, 10]],
                [[1, 4], [4, 5]],
                [[5, 7]],
                [[1, 10], [2, 3], [4, 6]],
                [[1, 2], [3, 4], [5, 6]],
            ][variant % 5]
        return [
            [[0, 1], [1, 2]],
            [[0, 1]],
            [],
            [[0, 1], [1, 2], [0, 2]],
            [[1, 0], [2, 1]],
        ][variant % 5]

    if "list[tuple" in a:
        return [[(1, 2)], [(1, 3), (2, 4)], [], [(0, 1), (1, 2)], [(2, 2), (1, 3)]][variant % 5]

    if "list[str]" in a or nm in ("tokens", "words", "ops"):
        return [["2", "1", "+"], ["4", "2", "/"], ["3"], ["1", "2", "*"], ["5", "3", "-"]][variant % 5]

    if "list[int]" in a or "list" in a:
        if "bit" in nm or "bin" in nm:
            return [[1, 0, 1, 1, 0], [], [0, 0, 0], [1, 1, 1], [0, 1, 0, 1]][variant % 5]
        if any(w in nm for w in ("weight", "cost", "price", "coin", "height", "stone", "pile")):
            return [[1, 2, 3, 4], [5], [3, 2, 2, 4], [2, 2, 2], [4, 1, 3, 2, 5]][variant % 5]
        return [[1, 2, 1], [], [5], [-2, 3, -1, 4], [4, 2, 2, 1, 3]][variant % 5]

    if "dict" in a:
        return [{}, {"a": 1}, {"a": 1, "b": 2}, {}, {"x": 0}][variant % 5]

    if "str" in a or nm in ("s", "text", "word", "s1", "s2", "encoded", "pattern"):
        return ["abca", "", "a", "abba", "abcabc"][variant % 5]

    if "float" in a:
        return [2.0, 0.5, 1.0, 4.0, 3.5][variant % 5]

    if "bool" in a:
        return [True, False, True, False, True][variant % 5]

    if "mod" in nm or "prime" in nm:
        return [7, 1000000007, 13, 97, 5][variant % 5]

    if nm in ("days", "hours", "k", "cap", "capacity", "limit", "target", "amount", "n", "m", "num_courses", "vertices"):
        if nm in ("n", "num_courses", "vertices"):
            return [3, 2, 1, 4, 4][variant % 5]
        if nm == "k":
            return [2, 1, 0, 2, 3][variant % 5]
        return [4, 2, 5, 3, 6][variant % 5]

    return [2, 1, 0, 3, 4][variant % 5]


def probe_python_function(code: str, max_steps_per_probe: int = 3000) -> dict[str, Any]:
    """
    Validate and behaviorally fingerprint a Python candidate function in < 1 ms without subprocesses.

    Key engineering detail: `_trace_guard` filters on `frame.f_code.co_filename == '<sandbox_candidate>'`
    and returns `None` for all external stdlib frames, so `from collections import deque` or `heapq`
    calls incur zero step-counter inflation while candidate infinite loops abort deterministically.

    Returns dict with keys:
      - `syntax_ok`: bool
      - `valid_probes`: int (0..5)
      - `timed_out`: bool
      - `fingerprint`: str (deterministic behavioral signature across the 5 boundary inputs)
      - `function_name`: str | None
    """
    code_clean = extract_python_code_block(code) if "```" in code else code.strip()
    if not code_clean or "def " not in code_clean:
        return {"syntax_ok": False, "valid_probes": 0, "timed_out": False, "fingerprint": "no_def", "function_name": None}

    try:
        tree = ast.parse(code_clean)
    except SyntaxError:
        return {"syntax_ok": False, "valid_probes": 0, "timed_out": False, "fingerprint": "syntax_err", "function_name": None}

    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_nodes:
        return {"syntax_ok": False, "valid_probes": 0, "timed_out": False, "fingerprint": "no_top_fn", "function_name": None}

    target_fn = fn_nodes[-1]
    has_return = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(target_fn))
    if not has_return:
        return {
            "syntax_ok": False,
            "valid_probes": 0,
            "timed_out": False,
            "fingerprint": "no_return",
            "function_name": target_fn.name,
        }

    arg_specs = [
        (ast.unparse(arg.annotation) if arg.annotation is not None else "", arg.arg)
        for arg in target_fn.args.args
    ]

    safe_globs = {
        "__builtins__": {
            "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool, "chr": chr, "dict": dict,
            "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float, "frozenset": frozenset,
            "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map, "max": max, "min": min,
            "ord": ord, "pow": pow, "range": range, "reversed": reversed, "round": round, "set": set,
            "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip, "Exception": Exception,
            "ValueError": ValueError, "IndexError": IndexError, "__import__": _safe_import,
        },
        "math": math,
        "heapq": heapq,
        "bisect": bisect,
        "collections": sys.modules["collections"],
        "itertools": itertools,
        "functools": functools,
        "deque": deque,
        "defaultdict": defaultdict,
        "Counter": Counter,
        "lru_cache": lru_cache,
    }

    steps = [0]

    def _trace_guard(frame, event, arg):
        if frame.f_code.co_filename == _SANDBOX_FILENAME:
            steps[0] += 1
            if steps[0] > max_steps_per_probe:
                raise TimeoutError("step_budget_exceeded")
            return _trace_guard
        return None

    prev_trace = sys.gettrace()
    hard_fail_excs = (
        NameError, UnboundLocalError, SyntaxError, AttributeError,
        RecursionError, ZeroDivisionError, TypeError, IndexError, KeyError,
    )
    valid_probes = 0
    out_parts = []
    try:
        sys.settrace(_trace_guard)
        compiled = compile(tree, _SANDBOX_FILENAME, "exec")
        exec(compiled, safe_globs)
        fn_obj = safe_globs.get(target_fn.name)
        if not callable(fn_obj):
            return {
                "syntax_ok": False,
                "valid_probes": 0,
                "timed_out": False,
                "fingerprint": "not_callable",
                "function_name": target_fn.name,
            }
        for v_idx in range(5):
            steps[0] = 0
            p_args = [copy.deepcopy(_synth_probe_arg(ann_s, a_nm, v_idx)) for ann_s, a_nm in arg_specs]
            try:
                res_val = fn_obj(*p_args)
                valid_probes += 1
                out_parts.append(repr(res_val)[:36])
            except TimeoutError:
                return {
                    "syntax_ok": True,
                    "valid_probes": 0,
                    "timed_out": True,
                    "fingerprint": "timeout_loop",
                    "function_name": target_fn.name,
                }
            except hard_fail_excs as exc:
                out_parts.append(f"ERR:{type(exc).__name__}")
            except ValueError:
                valid_probes += 1
                out_parts.append("VAL_GUARD")
    except TimeoutError:
        return {
            "syntax_ok": True,
            "valid_probes": 0,
            "timed_out": True,
            "fingerprint": "timeout_top",
            "function_name": target_fn.name,
        }
    except Exception:
        return {
            "syntax_ok": True,
            "valid_probes": 0,
            "timed_out": False,
            "fingerprint": "exec_err",
            "function_name": target_fn.name,
        }
    finally:
        sys.settrace(prev_trace)

    return {
        "syntax_ok": True,
        "valid_probes": valid_probes,
        "timed_out": False,
        "fingerprint": "OUT5:" + "|".join(out_parts),
        "function_name": target_fn.name,
    }
