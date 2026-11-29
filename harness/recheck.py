#!/usr/bin/env python3
"""Same-protocol recheck of a delivered implementation (DISPATCH-8, task 1).

Why this exists
---------------
Arms A and D measure their own delivery with hand-written bench scripts and
leave `detail: {}` in `results/bench_std.json`; arm C's numbers come from the
engine.  Comparing the two is comparing two protocols, not two optimizations.
This module re-measures an A/D delivery **once**, under the protocol the task
statement fixes, so the numbers can be put side by side:

  * one call per `torch.cuda.Event` pair, never wall clock;
  * a 32 MiB L2 buffer is zeroed before *every* measured round;
  * `warmup` rounds are discarded;
  * median over `iters` rounds (default 50 / 10, as in `bench_lib.py`).

Same code shape as `<attempt>/scripts/bench_lib.py:bench_gpu`, deliberately:
pre-created event pair per round, one `synchronize()` at the end.

Inputs are rebuilt the way the attempt itself built them: if the attempt ships
a `scripts/bench_*.py` (or `measure_final.py`) with a `make_inputs()` helper we
import and call it; otherwise we fall back to the construction that bench file
inlines (same shapes, dtype, distribution, seed).  `input_source` in the output
records which path was used.

Read-only: `sys.dont_write_bytecode` is set before any attempt module is
imported, so no `__pycache__` is written into the attempt directory.

Usage
-----
    HIP_VISIBLE_DEVICES=3 python3 -I harness/recheck.py --attempt <dir> \
        [--task moe-gating-l1] [--arm A] [--iters 50] [--warmup 10]

Prints exactly one JSON object (one line).  On any failure it prints
`{"unit": ..., "engine_recheck": false, "why": ...}` and exits 0 — a failed
recheck must never be mistakable for a measured number.
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import re
import statistics
import sys

# Must be set *before* importing anything that lives in the attempt directory.
sys.dont_write_bytecode = True

import torch  # noqa: E402

L2_FLUSH_BYTES = 32 * 1024 * 1024
DEFAULT_ITERS = 50
DEFAULT_WARMUP = 10

# Task ids the recheck knows how to build inputs for.  Aliases cover the
# label D's bench wrote into its own bench_std.json.
ALIASES = {"moe-gating-topk-softmax": "moe-gating-l1"}
TASKS = ("moe-gating-l1", "norm-fused-add-rmsnorm-l1", "mla-sparse-l1")

# Which of the attempt's bench scripts may carry a reusable `make_inputs`.
BENCH_CANDIDATES = {
    "moe-gating-l1": ("bench_gating.py", "bench_std.py", "final_bench.py"),
    "norm-fused-add-rmsnorm-l1": ("bench_std.py", "bench.py", "final_bench.py"),
    "mla-sparse-l1": ("measure_final.py", "bench_std.py", "final_bench.py"),
}


# --------------------------------------------------------------------------- io

def find_bench_std(attempt_dir: str) -> str | None:
    """Deliverable location, same two globs launch.py uses."""
    for rel in ("results/bench_std.json", "*/results/bench_std.json"):
        import glob

        hits = sorted(glob.glob(os.path.join(attempt_dir, rel)))
        if hits:
            return hits[0]
    return None


def parse_impl(impl: str) -> tuple[str, str]:
    """"scripts/foo.py:entry  —  prose" -> ("scripts/foo.py", "entry")."""
    head = str(impl).split("—", 1)[0]          # U+2014 EM DASH
    head = head.split(" - ", 1)[0].strip()
    if ":" not in head:
        raise ValueError(f"impl field has no 'file:entry': {impl!r}")
    rel, entry = head.rsplit(":", 1)
    rel, entry = rel.strip(), entry.strip()
    if not rel or not entry:
        raise ValueError(f"impl field is malformed: {impl!r}")
    return rel, entry


def _task_from_payload(payload: dict) -> str | None:
    t = str(payload.get("task") or "")
    return ALIASES.get(t, t if t in TASKS else None)


def infer_task(attempt_dir: str, payload: dict | None = None) -> str | None:
    for part in reversed(os.path.abspath(attempt_dir).split(os.sep)):
        if part in TASKS:
            return part
        if part in ALIASES:
            return ALIASES[part]
    return _task_from_payload(payload or {})


def infer_arm(attempt_dir: str) -> str | None:
    m = re.search(r"arm[-_]([A-Za-z])\b", os.path.abspath(attempt_dir))
    return m.group(1).upper() if m else None


# ------------------------------------------------------------------ input build

_MODSEQ = [0]


def _load_module(path: str, tag: str):
    """Import a file under a unique name; never share state across attempts."""
    _MODSEQ[0] += 1
    name = f"_opbench_recheck_{tag}_{_MODSEQ[0]}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fallback_inputs(task: str, ax: dict, dev: str):
    """The construction each attempt's own bench inlines (same seed/dtype)."""
    if task == "moe-gating-l1":
        # A: bench_gating.py; D: final_bench.py build_variants — fp32 randn.
        torch.manual_seed(0)
        g = torch.randn(int(ax["M"]), int(ax["E"]), device=dev,
                        dtype=torch.float32)
        return (g,)
    if task == "norm-fused-add-rmsnorm-l1":
        # A/D: bf16 randn for x, residual, weight.
        torch.manual_seed(0)
        M, H = int(ax["M"]), int(ax["H"])
        x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
        r = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
        w = torch.randn(H, device=dev, dtype=torch.bfloat16)
        return (x, r, w)
    if task == "mla-sparse-l1":
        # A: measure_final.py; D: bench_std.py — bf16 randn q/kv, uniform int32
        # indices in [0, SKV).  Neither attempt injects -1 slots on the graded
        # path, so the recheck does not either.
        S, H, D = int(ax["S"]), int(ax["H"]), int(ax["D"])
        SKV, KVG, TOPK = int(ax["SKV"]), int(ax["KVG"]), int(ax["TOPK"])
        g = torch.Generator(device=dev)
        g.manual_seed(0)
        q = torch.randn(S, H, D, device=dev, dtype=torch.bfloat16, generator=g)
        kv = torch.randn(SKV, KVG, D, device=dev, dtype=torch.bfloat16,
                         generator=g)
        idx = torch.randint(0, SKV, (S, KVG, TOPK), device=dev,
                            dtype=torch.int32, generator=g)
        return (q, kv, idx)
    raise ValueError(f"no fallback builder for task {task!r}")


def attempt_inputs(task: str, attempt_dir: str, ax: dict, dev: str):
    """Prefer the attempt's own make_inputs(); fall back to the inline recipe.

    Returns (tuple_of_tensors, source_string).
    """
    scripts = os.path.join(attempt_dir, "scripts")
    for fname in BENCH_CANDIDATES.get(task, ()):
        path = os.path.join(scripts, fname)
        if not os.path.exists(path):
            continue
        try:
            mod = _load_module(path, f"bench_{fname.replace('.', '_')}")
        except Exception:
            continue
        maker = getattr(mod, "make_inputs", None)
        if not callable(maker):
            continue
        try:
            params = list(inspect.signature(maker).parameters)
            first = params[0].lower() if params else ""
            kwargs = {}
            if "device" in params:
                kwargs["device"] = dev
            if first in ("m", "rows", "num_rows"):
                xs = maker(int(ax["M"]), int(ax["H"]), **kwargs) \
                    if len(params) >= 2 else maker(int(ax["M"]), **kwargs)
            elif first in ("ax", "axes", "shape", "case", "cfg"):
                xs = maker(ax, 0, **kwargs) if len(params) >= 2 \
                    else maker(ax, **kwargs)
            else:
                continue
        except Exception:
            continue
        if isinstance(xs, torch.Tensor):
            xs = (xs,)
        if not isinstance(xs, (tuple, list)) or not xs:
            continue
        return tuple(xs), f"{fname}:make_inputs"
    return _fallback_inputs(task, ax, dev), "fallback"


# ---------------------------------------------------------------------- calling

def _required_positional(fn) -> int:
    n = 0
    for p in inspect.signature(fn).parameters.values():
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) \
                and p.default is p.empty:
            n += 1
    return n


def make_call(task: str, fn, inputs: tuple, ax: dict):
    """Bind the delivered entry point to already-built inputs.

    Signatures differ per arm for MoE: A takes the gate tensor and returns
    cached output buffers, D takes explicit (gate, weights, indices) buffers.
    Everything else has one required signature; optional scalars are passed by
    keyword so both arms see the same call semantics.
    """
    names = list(inspect.signature(fn).parameters)

    if task == "moe-gating-l1":
        g = inputs[0]
        if _required_positional(fn) >= 2 or "topk_weights" in names:
            M, K = int(ax["M"]), int(ax["TOPK"])
            w = torch.empty(M, K, dtype=torch.float32, device=g.device)
            i = torch.empty(M, K, dtype=torch.int32, device=g.device)

            def call():
                return fn(g, w, i)
        else:

            def call():
                return fn(g)
        expected = [(int(ax["M"]), int(ax["TOPK"])),
                    (int(ax["M"]), int(ax["TOPK"]))]
        return call, expected

    if task == "norm-fused-add-rmsnorm-l1":
        x, r, w = inputs
        kwargs = {"eps": 1e-6} if "eps" in names else {}

        def call():
            return fn(x, r, w, **kwargs)
        M, H = int(ax["M"]), int(ax["H"])
        return call, [(M, H), (M, H)]

    if task == "mla-sparse-l1":
        q, kv, idx = inputs
        kwargs = {}
        if "sm_scale" in names:
            kwargs["sm_scale"] = int(ax["D"]) ** -0.5
        if "d_v" in names:
            kwargs["d_v"] = int(ax["DV"])

        def call():
            return fn(q, kv, idx, **kwargs)
        return call, [(int(ax["S"]), int(ax["H"]), int(ax["DV"]))]

    raise ValueError(f"no call binder for task {task!r}")


def _check_outputs(out, expected: list, uuid: str) -> None:
    got = list(out) if isinstance(out, (tuple, list)) else [out]
    if len(got) < len(expected):
        raise RuntimeError(
            f"{uuid}: entry returned {len(got)} value(s), expected {len(expected)}")
    for j, shape in enumerate(expected):
        t = got[j]
        if not isinstance(t, torch.Tensor):
            raise RuntimeError(f"{uuid}: output[{j}] is {type(t).__name__}, "
                               f"expected a tensor")
        if tuple(t.shape) != tuple(shape):
            raise RuntimeError(f"{uuid}: output[{j}].shape={tuple(t.shape)}, "
                               f"expected {tuple(shape)}")


# ---------------------------------------------------------------------- timing

def median_ms(fn, iters: int, warmup: int, dev: str,
              flush_bytes: int = L2_FLUSH_BYTES) -> float:
    """bench_lib.bench_gpu shape: events per round, flush outside the pair."""
    cache = torch.empty(flush_bytes, dtype=torch.uint8, device=dev)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        cache.zero_()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return float(statistics.median(times))


# ----------------------------------------------------------------------- entry

def recheck_attempt(attempt_dir: str, task: str | None = None,
                    arm: str | None = None, iters: int = DEFAULT_ITERS,
                    warmup: int = DEFAULT_WARMUP, dev: str = "cuda") -> dict:
    attempt_dir = os.path.abspath(attempt_dir)
    path = find_bench_std(attempt_dir)
    if path is None:
        raise FileNotFoundError(f"no results/bench_std.json under {attempt_dir}")
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)

    task = task or infer_task(attempt_dir, payload)
    arm = arm or infer_arm(attempt_dir) or "?"
    unit = f"{arm}/{task}" if task else f"{arm}/{os.path.basename(attempt_dir)}"
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r} (known: {', '.join(TASKS)})")
    if not payload.get("shapes"):
        raise ValueError("bench_std.json has no shapes")

    rel_impl, entry = parse_impl(payload.get("impl") or "")
    impl_path = os.path.join(attempt_dir, rel_impl)
    if not os.path.exists(impl_path):
        raise FileNotFoundError(f"impl file not found: {impl_path}")

    # The attempt's scripts import each other by bare name.
    scripts_dir = os.path.dirname(impl_path)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    os.chdir(attempt_dir)

    mod = _load_module(impl_path, "impl")
    fn = getattr(mod, entry, None)
    if not callable(fn):
        raise AttributeError(f"{rel_impl}:{entry} is not callable")

    per_shape = []
    for sh in payload["shapes"]:
        ax = sh.get("axes") or {}
        uuid = str(sh.get("uuid") or f"shape{len(per_shape)}")
        agent_ms = float(sh["median_ms"])

        inputs, source = attempt_inputs(task, attempt_dir, ax, dev)
        call, expected = make_call(task, fn, inputs, ax)

        # Shape gate before any timing: wrong shapes must fail loudly.
        _check_outputs(call(), expected, uuid)
        torch.cuda.synchronize()

        engine_ms = median_ms(call, iters, warmup, dev)
        div = abs(engine_ms - agent_ms) / engine_ms if engine_ms > 0 else None

        per_shape.append({
            "uuid": uuid,
            "axes": ax,
            "agent_ms": round(agent_ms, 6),
            "engine_ms": round(engine_ms, 6),
            "divergence": round(div, 4) if div is not None else None,
            "input_source": source,
        })

        del inputs, call
        torch.cuda.empty_cache()

    # bench_std lists the graded decode shape first (DISPATCH-8 §0 table uses
    # that column), so the headline is shapes[0].
    head = per_shape[0]
    return {
        "unit": unit,
        "task": task,
        "arm": arm,
        "attempt": attempt_dir,
        "impl": f"{rel_impl}:{entry}",
        "shape": head["uuid"],
        "axes": head["axes"],
        "agent_ms": head["agent_ms"],
        "engine_ms": head["engine_ms"],
        "divergence": head["divergence"],
        "engine_recheck": True,
        "iters": iters,
        "warmup": warmup,
        "l2_flush_bytes": L2_FLUSH_BYTES,
        "device": os.environ.get("HIP_VISIBLE_DEVICES"),
        "per_shape": per_shape,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--attempt", required=True,
                    help="attempt directory (contains results/bench_std.json)")
    ap.add_argument("--task", default=None, help="task id (inferred from path)")
    ap.add_argument("--arm", default=None, help="arm letter (inferred from path)")
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    ap.add_argument("--device", default="cuda",
                    help="torch device; HIP_VISIBLE_DEVICES does the pinning")
    args = ap.parse_args(argv)

    attempt = os.path.abspath(args.attempt)
    task = args.task or infer_task(attempt)
    arm = args.arm or infer_arm(attempt)
    unit = (f"{arm}/{task}" if task else
            f"{arm or '?'}/{os.path.basename(attempt)}")
    try:
        rec = recheck_attempt(attempt, task=task, arm=arm,
                              iters=args.iters, warmup=args.warmup,
                              dev=args.device)
    except Exception as exc:  # noqa: BLE001 - one bad unit must not stop a batch
        rec = {
            "unit": unit,
            "task": task,
            "arm": arm,
            "attempt": attempt,
            "engine_recheck": False,
            "why": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(rec, ensure_ascii=False))
        return 0

    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
