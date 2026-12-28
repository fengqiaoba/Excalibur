#!/usr/bin/env python3
"""
Excalibur M4.1 Offline & Corpus Expert Activation Profiler (tools/expert_profile.py).

Zero-dependency Python 3 tool (pure standard library; numpy NOT required) that:
  1. Reads/analyzes STRP v1 [40, 256] expert profiles (e.g.
     expert-profile-40x256.bin), float32[40,256] binaries,
     ffn_moe_topk-*.npy tensor dumps, or runtime JSON/JSONL routing traces.
  2. Computes optimal non-uniform per-layer VRAM slot quotas matching
     xcal::ExpertCache::warmup_from_scores (min_quota_per_layer floor + joint
     (layer, expert) marginal hit benefit) for Tier-32K (3,502 slots) and
     Tier-512K (3,398 slots), comparing theoretical hit rate h against uniform quotas.
  3. Exports STRP v1 .bin (81,944 B) + structured JSON summary.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import pathlib
import random
import re
import struct
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

NUM_LAYERS = 40
NUM_EXPERTS = 256
TOTAL_EXPERTS = NUM_LAYERS * NUM_EXPERTS  # 10,240
STRP_MAGIC = b"STRP"
STRP_VERSION = 1
STRP_FILE_BYTES = 24 + 2 * TOTAL_EXPERTS * 4  # 81,944
DEFAULT_STRP_PATH = pathlib.Path(
    os.environ.get("XCAL_EXPERT_PROFILE", "./packs/qwen4-35b-a3b-q8/expert-profile-40x256.bin")
)
DEFAULT_REF_DUMPS = pathlib.Path(os.environ.get("XCAL_REF_DIR", "./ref_dumps"))
DEFAULT_BUDGETS = (3502, 3501, 3398, 3397)


def read_strp_v1(path: pathlib.Path) -> Tuple[List[Tuple[int, int]], List[List[int]]]:
    """Reads an 81,944-byte STRP v1 profile and validates its 10,240 bijection."""
    raw = path.read_bytes()
    if len(raw) != STRP_FILE_BYTES:
        raise ValueError(f"{path}: expected {STRP_FILE_BYTES} B for STRP v1, got {len(raw)} B")
    magic, ver, n_layers, n_experts, n1, n2 = struct.unpack("<4s5I", raw[:24])
    if (
        magic != STRP_MAGIC
        or ver != STRP_VERSION
        or n_layers != NUM_LAYERS
        or n_experts != NUM_EXPERTS
        or n1 != TOTAL_EXPERTS
        or n2 != TOTAL_EXPERTS
    ):
        raise ValueError(
            f"{path}: invalid STRP header {(magic, ver, n_layers, n_experts, n1, n2)}"
        )
    packed_order = struct.unpack(f"<{TOTAL_EXPERTS}I", raw[24 : 24 + TOTAL_EXPERTS * 4])
    flat_ranks = struct.unpack(f"<{TOTAL_EXPERTS}I", raw[24 + TOTAL_EXPERTS * 4 :])

    order_pairs: List[Tuple[int, int]] = []
    seen = set()
    for k, word in enumerate(packed_order):
        layer = word & 0xFFFF
        expert = (word >> 16) & 0xFFFF
        if layer >= NUM_LAYERS or expert >= NUM_EXPERTS:
            raise ValueError(f"{path}: out-of-range packed entry at k={k}: {(layer, expert)}")
        if (layer, expert) in seen:
            raise ValueError(f"{path}: duplicate (layer, expert)={(layer, expert)} at k={k}")
        seen.add((layer, expert))
        if flat_ranks[layer * NUM_EXPERTS + expert] != k:
            raise ValueError(
                f"{path}: rank bijection mismatch at k={k} ({layer}, {expert}): "
                f"ranks={flat_ranks[layer * NUM_EXPERTS + expert]}"
            )
        order_pairs.append((layer, expert))

    ranks_2d = [
        list(flat_ranks[l * NUM_EXPERTS : (l + 1) * NUM_EXPERTS]) for l in range(NUM_LAYERS)
    ]
    return order_pairs, ranks_2d


def write_strp_v1(path: pathlib.Path, order_pairs: Sequence[Tuple[int, int]]) -> None:
    """Atomically writes an 81,944-byte STRP v1 profile from an ordered list of 10,240 pairs."""
    if len(order_pairs) != TOTAL_EXPERTS:
        raise ValueError(f"Expected {TOTAL_EXPERTS} pairs, got {len(order_pairs)}")
    packed = [0] * TOTAL_EXPERTS
    flat_ranks = [0] * TOTAL_EXPERTS
    seen = set()
    for rank, (layer, expert) in enumerate(order_pairs):
        if not (0 <= layer < NUM_LAYERS and 0 <= expert < NUM_EXPERTS):
            raise ValueError(f"Invalid (layer, expert)=({layer}, {expert}) at rank {rank}")
        if (layer, expert) in seen:
            raise ValueError(f"Duplicate (layer, expert)=({layer}, {expert}) at rank {rank}")
        seen.add((layer, expert))
        packed[rank] = ((expert & 0xFFFF) << 16) | (layer & 0xFFFF)
        flat_ranks[layer * NUM_EXPERTS + expert] = rank

    hdr = struct.pack(
        "<4s5I", STRP_MAGIC, STRP_VERSION, NUM_LAYERS, NUM_EXPERTS, TOTAL_EXPERTS, TOTAL_EXPERTS
    )
    payload = (
        hdr
        + struct.pack(f"<{TOTAL_EXPERTS}I", *packed)
        + struct.pack(f"<{TOTAL_EXPERTS}I", *flat_ranks)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, path)


def read_npy_ints_stdlib(path: pathlib.Path) -> Tuple[Tuple[int, ...], List[int]]:
    """Pure-stdlib NumPy .npy v1/v2/v3 integer array reader."""
    buf = path.read_bytes()
    if len(buf) < 10 or buf[:6] != b"\x93NUMPY":
        raise ValueError(f"{path}: not a valid .npy file")
    major = buf[6]
    if major == 1:
        hlen = struct.unpack("<H", buf[8:10])[0]
        hoff = 10
    elif major in (2, 3):
        hlen = struct.unpack("<I", buf[8:12])[0]
        hoff = 12
    else:
        raise ValueError(f"{path}: unsupported .npy major version {major}")

    hdr_str = buf[hoff : hoff + hlen].decode("latin1").strip()
    meta = ast.literal_eval(hdr_str)
    descr = str(meta["descr"])
    shape = tuple(int(x) for x in meta["shape"])
    count = 1
    for dim in shape:
        count *= dim

    dtype_map = {
        "<i4": ("i", 4),
        "=i4": ("i", 4),
        "<u4": ("I", 4),
        "=u4": ("I", 4),
        "<i2": ("h", 2),
        "<u2": ("H", 2),
        "<i8": ("q", 8),
        "<u8": ("Q", 8),
        "|i1": ("b", 1),
        "|u1": ("B", 1),
    }
    if descr not in dtype_map:
        raise ValueError(f"{path}: unsupported integer dtype descr '{descr}'")
    code, elem_bytes = dtype_map[descr]
    data_off = hoff + hlen
    need_bytes = count * elem_bytes
    if len(buf) - data_off < need_bytes:
        raise ValueError(f"{path}: truncated .npy payload")
    vals = list(struct.unpack(f"<{count}{code}", buf[data_off : data_off + need_bytes]))
    return shape, vals


def write_npy_i32_stdlib(path: pathlib.Path, shape: Tuple[int, ...], values: Sequence[int]) -> None:
    """Writes a standard little-endian int32 .npy v1 file using pure stdlib."""
    hdr_dict = f"{{'descr': '<i4', 'fortran_order': False, 'shape': {shape}, }}"
    pad_len = (16 - ((10 + len(hdr_dict) + 1) % 16)) % 16
    hdr_bytes = (hdr_dict + (" " * pad_len) + "\n").encode("ascii")
    prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr_bytes)) + hdr_bytes
    body = struct.pack(f"<{len(values)}i", *values)
    path.write_bytes(prefix + body)


def scores_from_strp_ranks(
    ranks_2d: Sequence[Sequence[int]], zipf_alpha: float = 0.0
) -> List[List[float]]:
    """
    Converts STRP global ranks (0=hottest .. 10239=coldest) into [40][256] scores.
    When zipf_alpha <= 0, emits exact ExpertCache::warmup_from_profile_file linear scores
    (10240 - rank). When zipf_alpha > 0, emits Zipf prior weights for hit-rate estimation.
    """
    out: List[List[float]] = [[0.0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    for l in range(NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            r = min(max(int(ranks_2d[l][e]), 0), TOTAL_EXPERTS - 1)
            if zipf_alpha > 0.0:
                layer_rank = r // NUM_LAYERS
                out[l][e] = 1.0 / math.pow(float(layer_rank + 2), zipf_alpha)
            else:
                out[l][e] = float(TOTAL_EXPERTS - r)
    return out


def aggregate_npy_paths(paths: Iterable[pathlib.Path]) -> Tuple[List[List[float]], Dict[str, Any]]:
    """Aggregates ffn_moe_topk-<layer>.npy dumps into [40][256] activation counts."""
    counts = [[0.0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    pat = re.compile(r"ffn_moe_topk-(\d+)\.npy$")
    files_used = 0
    layers_seen = set()
    total_events = 0

    for p in sorted(paths):
        m = pat.search(p.name)
        if not m:
            continue
        layer = int(m.group(1))
        if not (0 <= layer < NUM_LAYERS):
            continue
        _, vals = read_npy_ints_stdlib(p)
        files_used += 1
        layers_seen.add(layer)
        row = counts[layer]
        for eid in vals:
            if 0 <= eid < NUM_EXPERTS:
                row[eid] += 1.0
                total_events += 1

    meta = {
        "npy_files_used": files_used,
        "layers_covered": sorted(layers_seen),
        "total_routed_Selections": total_events,
    }
    return counts, meta


def aggregate_json_traces(paths: Iterable[pathlib.Path]) -> List[List[float]]:
    """Aggregates JSON ([40][256] matrix or dict) or JSONL routing traces."""
    counts = [[0.0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    for p in paths:
        txt = p.read_text(encoding="utf-8").strip()
        if not txt:
            continue
        if txt.startswith("{") or txt.startswith("["):
            try:
                obj = json.loads(txt)
                mat = obj.get("counts") if isinstance(obj, dict) else obj
                if isinstance(mat, list) and len(mat) == NUM_LAYERS:
                    for l in range(NUM_LAYERS):
                        for e in range(min(NUM_EXPERTS, len(mat[l]))):
                            counts[l][e] += float(mat[l][e])
                    continue
            except json.JSONDecodeError:
                pass
        for line in txt.splitlines():
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            l = int(ev["layer"])
            if 0 <= l < NUM_LAYERS:
                for eid in ev.get("experts", []):
                    if 0 <= int(eid) < NUM_EXPERTS:
                        counts[l][int(eid)] += float(ev.get("weight", 1.0))
    return counts


def compute_joint_order_and_selection(
    scores: Sequence[Sequence[float]],
    budget: int,
    min_quota_per_layer: int = 2,
) -> Tuple[List[Tuple[int, int]], List[int], List[Tuple[int, int]]]:
    """
    Exact Python mirror of xcal::ExpertCache::warmup_from_scores:
      1. Per-layer minimum floor (sorted by (-score, +expert)).
      2. Joint (layer, expert) marginal ranking across all remaining experts
         sorted by (-score, +layer, +expert).
    Returns:
      (selected_for_budget, per_layer_quotas[40], full_10240_strp_order)
    """
    budget = max(0, min(int(budget), TOTAL_EXPERTS))
    floor_q = min(int(min_quota_per_layer), budget // NUM_LAYERS) if budget > 0 else 0

    picked = [[False] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    floor_list: List[Tuple[int, int]] = []
    quotas = [0] * NUM_LAYERS

    for l in range(NUM_LAYERS):
        cands = sorted(range(NUM_EXPERTS), key=lambda e: (-scores[l][e], e))
        for e in cands[:floor_q]:
            picked[l][e] = True
            floor_list.append((l, e))
            quotas[l] += 1

    rem: List[Tuple[float, int, int]] = []
    for l in range(NUM_LAYERS):
        for e in range(NUM_EXPERTS):
            if not picked[l][e]:
                rem.append((scores[l][e], l, e))
    rem.sort(key=lambda item: (-item[0], item[1], item[2]))

    selected = list(floor_list)
    for _, l, e in rem:
        if len(selected) >= budget:
            break
        selected.append((l, e))
        quotas[l] += 1

    full_order = list(floor_list) + [(l, e) for _, l, e in rem]
    return selected, quotas, full_order


def compute_uniform_selection(
    scores: Sequence[Sequence[float]], budget: int
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Uniform per-layer quota allocation (base = budget // 40, rem = budget % 40)."""
    budget = max(0, min(int(budget), TOTAL_EXPERTS))
    base_q = budget // NUM_LAYERS
    rem_q = budget % NUM_LAYERS
    selected: List[Tuple[int, int]] = []
    quotas = [0] * NUM_LAYERS
    for l in range(NUM_LAYERS):
        q = min(NUM_EXPERTS, base_q + (1 if l < rem_q else 0))
        quotas[l] = q
        cands = sorted(range(NUM_EXPERTS), key=lambda e: (-scores[l][e], e))
        for e in cands[:q]:
            selected.append((l, e))
    return selected, quotas


def evaluate_hit_rate(
    weights: Sequence[Sequence[float]], selected: Sequence[Tuple[int, int]]
) -> float:
    """Computes theoretical VRAM hit rate h = sum_{(l,e) in selected} w[l][e] / sum w."""
    total_mass = sum(sum(row) for row in weights)
    if total_mass <= 0.0:
        return 0.0
    hit_mass = sum(weights[l][e] for l, e in selected)
    return hit_mass / total_mass


def compute_layer_entropies(weights: Sequence[Sequence[float]]) -> List[float]:
    """Computes per-layer Shannon entropy H_l in bits (max = 8.0 bits for 256 experts)."""
    entropies: List[float] = []
    for l in range(NUM_LAYERS):
        s = sum(weights[l])
        if s <= 0.0:
            entropies.append(0.0)
            continue
        h = 0.0
        for val in weights[l]:
            if val > 0.0:
                p = val / s
                h -= p * math.log2(p)
        entropies.append(round(h, 4))
    return entropies


def build_profile_report(
    alloc_scores: Sequence[Sequence[float]],
    mass_weights: Sequence[Sequence[float]],
    mass_kind: str,
    budgets: Sequence[int],
    min_quota: int,
    source_meta: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Tuple[int, int]]]:
    """Builds JSON summary for all target slot budgets and returns canonical STRP v1 order."""
    entropies = compute_layer_entropies(mass_weights)
    _, _, canonical_order = compute_joint_order_and_selection(
        alloc_scores, budget=3502, min_quota_per_layer=min_quota
    )

    budget_reports: Dict[str, Any] = {}
    for b in budgets:
        sel_joint, q_joint, _ = compute_joint_order_and_selection(
            alloc_scores, budget=b, min_quota_per_layer=min_quota
        )
        sel_unif, q_unif = compute_uniform_selection(alloc_scores, budget=b)
        h_joint = evaluate_hit_rate(mass_weights, sel_joint)
        h_unif = evaluate_hit_rate(mass_weights, sel_unif)
        mean_q = sum(q_joint) / NUM_LAYERS
        std_q = math.sqrt(sum((q - mean_q) ** 2 for q in q_joint) / NUM_LAYERS)
        budget_reports[str(b)] = {
            "budget_slots": b,
            "residency_pct": round(100.0 * b / TOTAL_EXPERTS, 3),
            "min_quota_floor": min_quota,
            "layer_quotas": q_joint,
            "quota_min": min(q_joint),
            "quota_max": max(q_joint),
            "quota_std": round(std_q, 3),
            "theoretical_hit_rate_joint": round(h_joint, 6),
            "theoretical_hit_rate_uniform": round(h_unif, 6),
            "hit_rate_gain_abs": round(h_joint - h_unif, 6),
            "hit_rate_gain_pct_pts": round(100.0 * (h_joint - h_unif), 4),
            "uniform_quotas": q_unif,
        }

    report = {
        "format": "STRP_v1",
        "num_layers": NUM_LAYERS,
        "num_experts_per_layer": NUM_EXPERTS,
        "total_experts": TOTAL_EXPERTS,
        "mass_model": mass_kind,
        "source": source_meta,
        "layer_entropy_bits": entropies,
        "layer_entropy_min_bits": min(entropies),
        "layer_entropy_max_bits": max(entropies),
        "budgets": budget_reports,
    }
    return report, canonical_order


def run_self_test(strp_path: pathlib.Path) -> int:
    """Runs deterministic verification against STRP v1 and heterogeneous .npy traces."""
    print("[expert_profile] Starting --self-test ...")

    # 1. Verify production STRP v1 seed file (or synthetic STRP fixture if offline)
    used_real_strp = False
    if strp_path.exists():
        order_pairs, ranks_2d = read_strp_v1(strp_path)
        used_real_strp = True
        with tempfile.TemporaryDirectory() as td:
            rt_bin = pathlib.Path(td) / "roundtrip.bin"
            write_strp_v1(rt_bin, order_pairs)
            if rt_bin.read_bytes() != strp_path.read_bytes():
                raise AssertionError("STRP v1 round-trip byte mismatch against production file")
        alloc_s = scores_from_strp_ranks(ranks_2d, zipf_alpha=0.0)
        mass_w = scores_from_strp_ranks(ranks_2d, zipf_alpha=1.08)
        rep, _ = build_profile_report(
            alloc_s, mass_w, "rank_prior_zipf_1.08", DEFAULT_BUDGETS, 2, {"path": str(strp_path)}
        )
        for b_key, expected in (("3502", 3502), ("3398", 3398)):
            b_info = rep["budgets"][b_key]
            assert sum(b_info["layer_quotas"]) == expected
            assert b_info["quota_min"] >= 2
        print(
            f"[PASS] Production STRP v1 verified ({strp_path}, {STRP_FILE_BYTES} B, "
            f"3502-slot Zipf h={rep['budgets']['3502']['theoretical_hit_rate_joint']:.4f}, "
            f"3398-slot Zipf h={rep['budgets']['3398']['theoretical_hit_rate_joint']:.4f})"
        )
    else:
        print(f"[INFO] {strp_path} not present locally; testing synthetic STRP v1 bijection...")

    # 2. Verify real ref_dumps ffn_moe_topk-*.npy reader if available
    if DEFAULT_REF_DUMPS.exists():
        npy_files = list(DEFAULT_REF_DUMPS.rglob("ffn_moe_topk-*.npy"))
        if npy_files:
            _, npy_meta = aggregate_npy_paths(npy_files[:8])
            assert npy_meta["npy_files_used"] > 0 and npy_meta["total_routed_Selections"] > 0
            print(
                f"[PASS] Pure-stdlib .npy reader parsed {npy_meta['npy_files_used']} real "
                f"ref_dumps files ({npy_meta['total_routed_Selections']} routed selections)"
            )

    # 3. Verify heterogeneous-entropy 40-layer .npy corpus -> non-uniform gain & STRP equivalence
    rng = random.Random(20260417)
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        for l in range(NUM_LAYERS):
            # Alternate concentrated layers (sharp Zipf alpha=1.85) and flat layers (alpha=0.35)
            alpha = 1.85 if (l % 2 == 0) else 0.35
            perm = list(range(NUM_EXPERTS))
            rng.shuffle(perm)
            weights = [0.0] * NUM_EXPERTS
            for rank_idx, eid in enumerate(perm):
                weights[eid] = 1000.0 / math.pow(float(rank_idx + 1), alpha)
            # Synthesize deterministic integer top-k draws proportional to weights
            top_vals: List[int] = []
            tot_w = sum(weights)
            for eid in range(NUM_EXPERTS):
                cnt = max(0, int(round(weights[eid] / tot_w * 3200.0)))
                top_vals.extend([eid] * cnt)
            pad_rem = (-len(top_vals)) % 8
            top_vals.extend([perm[0]] * pad_rem)
            write_npy_i32_stdlib(
                tdir / f"ffn_moe_topk-{l}.npy", (len(top_vals) // 8, 8), top_vals
            )

        counts, meta = aggregate_npy_paths(tdir.glob("ffn_moe_topk-*.npy"))
        assert meta["npy_files_used"] == NUM_LAYERS
        rep, strp_order = build_profile_report(
            counts, counts, "empirical_counts", (3502, 3398), 2, meta
        )
        out_bin = tdir / "profile_out.bin"
        write_strp_v1(out_bin, strp_order)
        _, reload_ranks = read_strp_v1(out_bin)
        reload_scores = scores_from_strp_ranks(reload_ranks, zipf_alpha=0.0)

        for budget in (3502, 3398):
            b_rep = rep["budgets"][str(budget)]
            assert sum(b_rep["layer_quotas"]) == budget
            assert b_rep["quota_min"] >= 2
            assert b_rep["quota_max"] > b_rep["quota_min"] + 40
            assert b_rep["hit_rate_gain_abs"] > 0.03, f"Expected >3% gain, got {b_rep}"
            # Verify reloaded STRP v1 produces 100% identical quotas in ExpertCache
            _, reload_quotas, _ = compute_joint_order_and_selection(reload_scores, budget, 2)
            assert reload_quotas == b_rep["layer_quotas"], "STRP reload quota mismatch!"

        print(
            f"[PASS] Heterogeneous 40x256 .npy corpus + STRP v1 parity verified: "
            f"3502-slot h_joint={rep['budgets']['3502']['theoretical_hit_rate_joint']:.4f} vs "
            f"h_unif={rep['budgets']['3502']['theoretical_hit_rate_uniform']:.4f} "
            f"(+{rep['budgets']['3502']['hit_rate_gain_pct_pts']:.2f} pp), "
            f"3398-slot h_joint={rep['budgets']['3398']['theoretical_hit_rate_joint']:.4f} "
            f"(+{rep['budgets']['3398']['hit_rate_gain_pct_pts']:.2f} pp)"
        )

    print(f"[expert_profile] ALL SELF-TESTS PASSED (production_strp={used_real_strp}).")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Excalibur M4.1 40x256 Expert Quota Profiler")
    ap.add_argument("--strp", type=pathlib.Path, default=None, help="Input STRP v1 or raw .bin")
    ap.add_argument("--npy-dir", type=pathlib.Path, action="append", default=[], help="Dir of ffn_moe_topk-*.npy")
    ap.add_argument("--json-trace", type=pathlib.Path, action="append", default=[], help="JSON/JSONL trace path")
    ap.add_argument("--seed-strp", type=pathlib.Path, default=DEFAULT_STRP_PATH, help="Fallback STRP v1 prior")
    ap.add_argument("--min-quota", type=int, default=2, help="Per-layer minimum VRAM slot floor")
    ap.add_argument("--zipf-alpha", type=float, default=1.08, help="Zipf exponent for rank-only STRP hit estimate")
    ap.add_argument("--budgets", type=str, default="3502,3501,3398,3397", help="Comma-separated slot budgets")
    ap.add_argument("--out-bin", type=pathlib.Path, default=None, help="Output STRP v1 .bin path")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="Output JSON summary path")
    ap.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    args = ap.parse_args(argv)

    if args.self_test:
        target_strp = args.strp if args.strp is not None else DEFAULT_STRP_PATH
        return run_self_test(target_strp)

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    counts = [[0.0] * NUM_EXPERTS for _ in range(NUM_LAYERS)]
    source_meta: Dict[str, Any] = {}
    has_empirical = False

    if args.npy_dir:
        all_npys: List[pathlib.Path] = []
        for d in args.npy_dir:
            all_npys.extend(d.rglob("ffn_moe_topk-*.npy") if d.is_dir() else [d])
        npy_counts, npy_meta = aggregate_npy_paths(all_npys)
        for l in range(NUM_LAYERS):
            for e in range(NUM_EXPERTS):
                counts[l][e] += npy_counts[l][e]
        source_meta.update(npy_meta)
        has_empirical = any(sum(r) > 0.0 for r in counts)

    if args.json_trace:
        j_counts = aggregate_json_traces(args.json_trace)
        for l in range(NUM_LAYERS):
            for e in range(NUM_EXPERTS):
                counts[l][e] += j_counts[l][e]
        source_meta["json_traces"] = [str(p) for p in args.json_trace]
        has_empirical = has_empirical or any(sum(r) > 0.0 for r in counts)

    strp_in = args.strp if args.strp is not None else (DEFAULT_STRP_PATH if not has_empirical else None)
    if has_empirical:
        # Backfill any unprofiled layers cleanly using seed STRP prior scaled smoothly
        if args.seed_strp and args.seed_strp.exists():
            _, seed_ranks = read_strp_v1(args.seed_strp)
            seed_w = scores_from_strp_ranks(seed_ranks, zipf_alpha=args.zipf_alpha)
            active_sums = [sum(r) for r in counts if sum(r) > 0.0]
            mean_layer_sum = (sum(active_sums) / len(active_sums)) if active_sums else 1.0
            for l in range(NUM_LAYERS):
                if sum(counts[l]) == 0.0:
                    sw = sum(seed_w[l]) or 1.0
                    counts[l] = [v * (mean_layer_sum / sw) for v in seed_w[l]]
                else:
                    # Tiny deterministic tie-breaker from seed STRP
                    for e in range(NUM_EXPERTS):
                        counts[l][e] += (TOTAL_EXPERTS - seed_ranks[l][e]) * 1e-9
        alloc_scores = counts
        mass_weights = counts
        mass_kind = "empirical_counts"
    elif strp_in is not None and strp_in.exists():
        raw_sz = strp_in.stat().st_size
        source_meta["input_bin"] = str(strp_in)
        if raw_sz == STRP_FILE_BYTES:
            _, ranks_2d = read_strp_v1(strp_in)
            alloc_scores = scores_from_strp_ranks(ranks_2d, zipf_alpha=0.0)
            mass_weights = scores_from_strp_ranks(ranks_2d, zipf_alpha=args.zipf_alpha)
            mass_kind = f"rank_prior_zipf_{args.zipf_alpha}"
        elif raw_sz == TOTAL_EXPERTS * 4:
            vals = struct.unpack(f"<{TOTAL_EXPERTS}f", strp_in.read_bytes())
            alloc_scores = [list(vals[l * NUM_EXPERTS : (l + 1) * NUM_EXPERTS]) for l in range(NUM_LAYERS)]
            mass_weights = alloc_scores
            mass_kind = "raw_float32_40x256"
        else:
            raise ValueError(f"Unsupported binary size {raw_sz} for {strp_in}")
    else:
        ap.error("Provide --strp, --npy-dir, --json-trace, or --self-test")
        return 2

    report, canonical_order = build_profile_report(
        alloc_scores, mass_weights, mass_kind, budgets, args.min_quota, source_meta
    )

    if args.out_bin is not None:
        write_strp_v1(args.out_bin, canonical_order)
        report["exported_strp_bin"] = str(args.out_bin)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for b_str, b_info in report["budgets"].items():
        print(
            f"[budget={b_str:>4s}] residency={b_info['residency_pct']:5.2f}% | "
            f"quota min/max/std={b_info['quota_min']}/{b_info['quota_max']}/{b_info['quota_std']:.2f} | "
            f"h_joint={b_info['theoretical_hit_rate_joint']:.4f} vs "
            f"h_unif={b_info['theoretical_hit_rate_uniform']:.4f} "
            f"(+{b_info['hit_rate_gain_pct_pts']:.2f} pp)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
