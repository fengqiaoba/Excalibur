#!/usr/bin/env python3
"""Single-process multi-arm ABBA GPU kernel fast-screening & selection driver (M1.2 / M6.1).

Implements docs/05-KERNELS-GPU-AND-CPU.md §4:
  1. Single-process real-weight probe execution (`build/probe_kernels`).
  2. ABBA interleaved timing (`base1 -> cand -> cand -> base2`) with 96 MiB MALL flush,
     0xFF NaN-poison buffer check, numerical parity check, and base1/base2 drift monitor
     (>10% NOISY, >20% PAUSE + automatic retry).
  3. Two-stage tournament: Fast Screen (reps=3, <1.02x survival) -> Slow Confirm (reps=9,
     median_ratio < 1.0 and >= 3 shapes with `cand_p90 < base_p10` robust win) ->
     Head-to-Head ABBA Championship Duel + >= 82% of M0.2 VRAM ceiling (539.81 GB/s) gate.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

M02_VRAM_CEILING_GBS = 539.81
HARD_GATE_PCT = 82.0
HARD_GATE_GBS = M02_VRAM_CEILING_GBS * (HARD_GATE_PCT / 100.0)  # 442.6442 GB/s


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def analyze_record(rec: dict) -> dict:
    b1 = [float(x) for x in rec["base1_ms"]]
    b2 = [float(x) for x in rec["base2_ms"]]
    base_all = b1 + b2
    cand_all = [float(x) for x in rec["cand_ms"]]

    b1_p10 = percentile(b1, 0.10)
    b2_p10 = percentile(b2, 0.10)
    drift = abs(b1_p10 - b2_p10) / max(b1_p10, 1e-9)
    noise_state = "PAUSE" if drift > 0.20 else ("NOISY" if drift > 0.10 else "CLEAN")

    base_p10 = percentile(base_all, 0.10)
    base_p50 = percentile(base_all, 0.50)
    base_p90 = percentile(base_all, 0.90)

    cand_p10 = percentile(cand_all, 0.10)
    cand_p50 = percentile(cand_all, 0.50)
    cand_p90 = percentile(cand_all, 0.90)

    total_bytes = float(rec["total_bytes"])
    cand_gbs_p50 = (total_bytes / (cand_p50 * 1e-3)) / 1e9
    cand_gbs_p10 = (total_bytes / (cand_p10 * 1e-3)) / 1e9
    base_gbs_p50 = (total_bytes / (base_p50 * 1e-3)) / 1e9

    out = dict(rec)
    out.update({
        "drift_pct": drift * 100.0,
        "noise_state": noise_state,
        "base_p10_ms": base_p10,
        "base_p50_ms": base_p50,
        "base_p90_ms": base_p90,
        "cand_p10_ms": cand_p10,
        "cand_p50_ms": cand_p50,
        "cand_p90_ms": cand_p90,
        "ratio_p50": cand_p50 / max(base_p50, 1e-9),
        "robust_win": bool(rec["parity_ok"]) and (cand_p90 < base_p10),
        "base_gbs_p50": base_gbs_p50,
        "cand_gbs_p50": cand_gbs_p50,
        "cand_gbs_p10": cand_gbs_p10,
        "cand_ceiling_pct_p50": (cand_gbs_p50 / M02_VRAM_CEILING_GBS) * 100.0,
    })
    return out


def run_probe(probe_bin: Path,
              pack_dir: Path,
              dtype: str,
              shape: str,
              base_id: int,
              arms: List[int],
              ntoks: List[int],
              reps: int,
              warmup: int) -> List[dict]:
    cmd = [
        str(probe_bin),
        "--pack", str(pack_dir),
        "--dtype", dtype,
        "--shape", shape,
        "--base", str(base_id),
        "--arms", ",".join(str(a) for a in arms),
        "--ntok", ",".join(str(t) for t in ntoks),
        "--reps", str(reps),
        "--warmup", str(warmup),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    records = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            records.append(analyze_record(json.loads(line)))
    return records


def run_with_pause_retry(probe_bin: Path,
                         pack_dir: Path,
                         dtype: str,
                         base_id: int,
                         arms: List[int],
                         ntoks: List[int],
                         reps: int,
                         warmup: int,
                         max_retries: int = 2) -> List[dict]:
    recs = run_probe(probe_bin, pack_dir, dtype, "all", base_id, arms, ntoks, reps, warmup)
    for attempt in range(max_retries):
        paused = [r for r in recs if r["noise_state"] == "PAUSE"]
        if not paused:
            break
        print(f"  [PAUSE] {len(paused)} noisy measurements (>20% drift); sleeping 2.0s and re-probing...")
        time.sleep(2.0)
        fixed_map: Dict[Tuple[str, int, int], dict] = {}
        for pr in paused:
            sub = run_probe(
                probe_bin, pack_dir, dtype, pr["shape"], base_id,
                [pr["cand_id"]], [pr["ntok"]], reps, warmup)
            for sr in sub:
                fixed_map[(sr["shape"], sr["ntok"], sr["cand_id"])] = sr
        recs = [fixed_map.get((r["shape"], r["ntok"], r["cand_id"]), r) for r in recs]
    return recs


def summarize_dtype(dtype_label: str,
                    cold_primary_shape: str,
                    slow_recs: List[dict]) -> Tuple[int, str, dict]:
    by_arm: Dict[int, List[dict]] = {}
    arm_names: Dict[int, str] = {}
    for r in slow_recs:
        cid = r["cand_id"]
        by_arm.setdefault(cid, []).append(r)
        arm_names[cid] = r["cand_name"]

    print(f"\n=== [{dtype_label}] Stage 2 Slow-Confirm Results (reps=9, 18 ABBA samples/arm/shape) ===")
    print(f"{'Arm':18s} {'MedRatio':>9s} {'RobustWins':>11s} {'Cold_T1_GB/s':>13s} "
          f"{'Ceil%':>7s} {'Cold_p90<Base_p10':>20s} {'Status':>10s}")
    print("-" * 94)

    summaries = {}
    best_arm = -1
    best_key = (-1, -1.0, 1e9)

    for cid in sorted(by_arm.keys()):
        rs = by_arm[cid]
        parity_all = all(r["parity_ok"] for r in rs)
        med_ratio = percentile([r["ratio_p50"] for r in rs], 0.50)
        robust_wins = sum(1 for r in rs if r["robust_win"])
        total_cases = len(rs)

        cold_t1 = next((r for r in rs if r["shape"] == cold_primary_shape and r["ntok"] == 1), rs[0])
        cold_gbs = cold_t1["cand_gbs_p50"]
        cold_pct = cold_t1["cand_ceiling_pct_p50"]
        p90_vs_p10 = f"{cold_t1['cand_p90_ms']:.3f} < {cold_t1['base_p10_ms']:.3f} ms"

        qualifies = parity_all and (med_ratio < 1.0) and (robust_wins >= min(3, total_cases))
        status = "QUALIFIED" if qualifies else "REJECTED"
        print(f"{cid}:{arm_names[cid]:16s} {med_ratio:8.4f}x {robust_wins:5d}/{total_cases:<5d} "
              f"{cold_gbs:10.2f} GB/s {cold_pct:6.2f}% {p90_vs_p10:>20s} {status:>10s}")

        summaries[cid] = {
            "cand_id": cid,
            "cand_name": arm_names[cid],
            "parity_all": parity_all,
            "median_ratio_p50": med_ratio,
            "robust_wins": robust_wins,
            "total_cases": total_cases,
            "qualifies": qualifies,
            "cold_primary_t1_gbs_p50": cold_gbs,
            "cold_primary_t1_ceiling_pct": cold_pct,
            "cold_primary_t1_p10_ms": cold_t1["cand_p10_ms"],
            "cold_primary_t1_p50_ms": cold_t1["cand_p50_ms"],
            "cold_primary_t1_p90_ms": cold_t1["cand_p90_ms"],
            "cold_base_t1_p10_ms": cold_t1["base_p10_ms"],
        }

        # Rank qualified arms primarily by uncached primary cold VRAM GB/s & overall median speedup
        rank_key = (1 if qualifies else 0, cold_gbs, -med_ratio)
        if rank_key > best_key:
            best_key = rank_key
            best_arm = cid

    return best_arm, arm_names.get(best_arm, "none"), summaries


def main() -> int:
    ap = argparse.ArgumentParser(description="Excalibur single-process multi-arm ABBA kernel tuner")
    root_dir = Path(os.environ.get("XCAL_ROOT", "."))
    ap.add_argument("--probe", type=Path, default=root_dir / "build/probe_kernels")
    ap.add_argument("--pack", type=Path, default=Path(os.environ.get("XCAL_PACK_DIR", str(root_dir / "packs/qwen4-35b-a3b-q8"))))
    ap.add_argument("--out", type=Path, default=root_dir / "logs/m1_2_abba_report.json")
    ap.add_argument("--candidate-arms", type=str, default="1,2,3,4,5,6,7,8")
    args = ap.parse_args()

    all_cands = [int(x) for x in args.candidate_arms.split(",") if x.strip()]
    print(f"[xcal-kernel-iter] M0.2 VRAM ceiling = {M02_VRAM_CEILING_GBS:.2f} GB/s | "
          f"M1.2 >= {HARD_GATE_PCT:.1f}% gate = {HARD_GATE_GBS:.2f} GB/s")

    # Stage 1: Fast Screen (reps=3, ntok=1,4) in a SINGLE probe_kernels invocation
    print("\n[Stage 1] Running single-process ABBA Fast Screen (reps=3, ntok=1,4) across Q8_0S & BF16...")
    fast_recs = run_probe(args.probe, args.pack, "all", "all", 0, all_cands, [1, 4], reps=3, warmup=2)

    q8_survivors = []
    bf16_survivors = []
    for dtype_key, surv_list in [("q8_0s", q8_survivors), ("bf16", bf16_survivors)]:
        for cid in all_cands:
            sub = [r for r in fast_recs if r["dtype"] == dtype_key and r["cand_id"] == cid]
            if not sub:
                continue
            parity_ok = all(r["parity_ok"] for r in sub)
            med_ratio = percentile([r["ratio_p50"] for r in sub], 0.50)
            if parity_ok and med_ratio <= 1.02:
                surv_list.append(cid)
            else:
                print(f"  [FastScreen-Drop] {dtype_key} arm {cid} ({sub[0]['cand_name']}): "
                      f"parity={parity_ok}, med_ratio={med_ratio:.4f}x")

    print(f"  Q8_0S survivors : {q8_survivors}")
    print(f"  BF16  survivors : {bf16_survivors}")
    if not q8_survivors or not bf16_survivors:
        print("FATAL: No candidate arms survived Stage 1 fast screen!", file=sys.stderr)
        return 1

    # Stage 2: Slow Confirm (reps=9, ntok=1,2,4)
    print("\n[Stage 2] Running ABBA Slow Confirm (reps=9, ntok=1,2,4)...")
    q8_slow = run_with_pause_retry(args.probe, args.pack, "q8", 0, q8_survivors, [1, 2, 4], reps=9, warmup=3)
    bf16_slow = run_with_pause_retry(args.probe, args.pack, "bf16", 0, bf16_survivors, [1, 2, 4], reps=9, warmup=3)

    q8_win_id, q8_win_name, q8_summary = summarize_dtype("Q8_0S", "q8_lm_head_248k", q8_slow)
    bf16_win_id, bf16_win_name, bf16_summary = summarize_dtype("BF16", "bf16_cold_65k", bf16_slow)

    # Stage 3: Head-to-head ABBA duel between top slab arm and top non-slab grid arm
    duels = []
    q8_grid_arms = [a for a in q8_survivors if a in (1, 2, 3, 4) and a != q8_win_id]
    if q8_grid_arms:
        best_q8_grid = max(q8_grid_arms, key=lambda a: q8_summary[a]["cold_primary_t1_gbs_p50"])
        duels.extend(run_probe(args.probe, args.pack, "q8", "q8_lm_head_248k",
                               best_q8_grid, [q8_win_id], [1, 4], reps=9, warmup=3))
    bf16_grid_arms = [a for a in bf16_survivors if a in (1, 2, 3, 4) and a != bf16_win_id]
    if bf16_grid_arms:
        best_bf16_grid = max(bf16_grid_arms, key=lambda a: bf16_summary[a]["cold_primary_t1_gbs_p50"])
        duels.extend(run_probe(args.probe, args.pack, "bf16", "bf16_cold_65k",
                               best_bf16_grid, [bf16_win_id], [1, 4], reps=9, warmup=3))

    if duels:
        print("\n=== [Stage 3] Head-to-Head ABBA Duel (Winner vs Best Standard-Grid Runner-Up) ===")
        for d in duels:
            print(f"  {d['shape']:18s} T={d['ntok']}: {d['cand_name']} vs {d['base_name']} -> "
                  f"ratio={d['ratio_p50']:.4f}x | cand_p50={d['cand_gbs_p50']:.2f} GB/s "
                  f"({d['cand_ceiling_pct_p50']:.2f}%) | robust_win(p90<p10)={d['robust_win']}")

    q8_best = q8_summary[q8_win_id]
    bf16_best = bf16_summary[bf16_win_id]
    q8_gate_ok = q8_best["qualifies"] and (q8_best["cold_primary_t1_gbs_p50"] >= HARD_GATE_GBS)
    bf16_gate_ok = bf16_best["qualifies"] and (bf16_best["cold_primary_t1_gbs_p50"] >= HARD_GATE_GBS)

    report = {
        "m02_vram_ceiling_gbs": M02_VRAM_CEILING_GBS,
        "hard_gate_pct": HARD_GATE_PCT,
        "hard_gate_gbs": HARD_GATE_GBS,
        "winners": {
            "q8_0s": q8_best,
            "bf16": bf16_best,
        },
        "gates_passed": bool(q8_gate_ok and bf16_gate_ok),
        "q8_arm_summaries": q8_summary,
        "bf16_arm_summaries": bf16_summary,
        "duels": duels,
        "stage1_fast_records": fast_recs,
        "stage2_q8_records": q8_slow,
        "stage2_bf16_records": bf16_slow,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Final ABBA Selection & M1.2 Bandwidth Gate Summary ===")
    print(f"  Q8_0S Winner : Arm {q8_win_id} ({q8_win_name}) -> "
          f"output.weight [248320,2048] (516 MiB) = {q8_best['cold_primary_t1_gbs_p50']:.2f} GB/s "
          f"({q8_best['cold_primary_t1_ceiling_pct']:.2f}% of {M02_VRAM_CEILING_GBS} GB/s) "
          f"[{'PASS' if q8_gate_ok else 'FAIL'}]")
    print(f"  BF16  Winner : Arm {bf16_win_id} ({bf16_win_name}) -> "
          f"bf16_cold_65k [65536,2048]  (256 MiB) = {bf16_best['cold_primary_t1_gbs_p50']:.2f} GB/s "
          f"({bf16_best['cold_primary_t1_ceiling_pct']:.2f}% of {M02_VRAM_CEILING_GBS} GB/s) "
          f"[{'PASS' if bf16_gate_ok else 'FAIL'}]")
    print(f"  Report saved : {args.out}")

    return 0 if (q8_gate_ok and bf16_gate_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
