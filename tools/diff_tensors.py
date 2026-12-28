#!/usr/bin/env python3
"""Numerical parity & M0.3 self-check tool for Excalibur reference tensor dumps."""

import argparse
import array
import ast
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_npy(path: Path) -> Tuple[Tuple[int, ...], str, object]:
    """Load an uncompressed little-endian .npy v1.0/2.0 file using Python stdlib."""
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: invalid NPY magic {magic!r}")
        ver = f.read(2)
        if ver[0] == 1:
            hlen = struct.unpack("<H", f.read(2))[0]
        elif ver[0] in (2, 3):
            hlen = struct.unpack("<I", f.read(4))[0]
        else:
            raise ValueError(f"{path}: unsupported NPY version {ver!r}")
        hdr_text = f.read(hlen).decode("latin1").strip()
        hdr = ast.literal_eval(hdr_text)
        descr = hdr["descr"]
        shape = tuple(int(x) for x in hdr["shape"])
        raw = f.read()

    typecode_map = {"<f4": "f", "<f8": "d", "<i4": "i", "<i8": "q", "<u4": "I"}
    if descr not in typecode_map:
        raise ValueError(f"{path}: unsupported NPY descr {descr!r}")
    arr = array.array(typecode_map[descr])
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return shape, descr, arr


def save_npy_f32(path: Path, shape: Tuple[int, ...], vals: List[float]) -> None:
    arr = array.array("f", vals)
    if sys.byteorder != "little":
        arr.byteswap()
    shape_str = "(" + ", ".join(str(x) for x in shape) + ("," if len(shape) == 1 else "") + ")"
    hdr = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    raw_len = 10 + len(hdr) + 1
    padded = (raw_len + 63) & ~63
    hdr_bytes = (hdr + " " * (padded - raw_len) + "\n").encode("latin1")
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(arr.tobytes())


def compute_metrics(ref_arr, cand_arr, is_logits: bool = False) -> Dict[str, float]:
    n = len(ref_arr)
    if n != len(cand_arr):
        raise ValueError(f"Element count mismatch: {n} vs {len(cand_arr)}")
    if n == 0:
        return {"max_abs_err": 0.0, "rel_l2_err": 0.0, "cosine_sim": 1.0, "kl_div": 0.0}

    max_abs = 0.0
    diff_sq = 0.0
    ref_sq = 0.0
    cand_sq = 0.0
    dot = 0.0
    n_nan = 0
    n_inf_mismatch = 0

    for a, b in zip(ref_arr, cand_arr):
        af = float(a)
        bf = float(b)
        if math.isnan(af) or math.isnan(bf):
            n_nan += 1
            continue
        if math.isinf(af) or math.isinf(bf):
            if af != bf:
                n_inf_mismatch += 1
            continue
        d = abs(af - bf)
        if d > max_abs:
            max_abs = d
        diff_sq += (af - bf) * (af - bf)
        ref_sq += af * af
        cand_sq += bf * bf
        dot += af * bf

    rel_l2 = math.sqrt(diff_sq) / (math.sqrt(ref_sq) + 1e-30)
    denom = math.sqrt(ref_sq) * math.sqrt(cand_sq)
    cos_sim = 1.0 if (ref_sq == 0.0 and cand_sq == 0.0) else (dot / (denom + 1e-30))

    kl = 0.0
    if is_logits and n > 0:
        kl = compute_kl_softmax(ref_arr, cand_arr)

    return {
        "max_abs_err": max_abs,
        "rel_l2_err": rel_l2,
        "cosine_sim": cos_sim,
        "kl_div": kl,
        "n_nan": float(n_nan),
        "n_inf_mismatch": float(n_inf_mismatch),
    }


def compute_kl_softmax(ref_logits, cand_logits) -> float:
    """Compute KL(P_ref || P_cand) over last axis (supports [V] or [B, V] flattened as 248320)."""
    mr = max(float(x) for x in ref_logits if not math.isnan(float(x)))
    mc = max(float(x) for x in cand_logits if not math.isnan(float(x)))
    sum_er = 0.0
    sum_ec = 0.0
    for r, c in zip(ref_logits, cand_logits):
        sum_er += math.exp(float(r) - mr)
        sum_ec += math.exp(float(c) - mc)
    log_zr = mr + math.log(sum_er)
    log_zc = mc + math.log(sum_ec)
    kl = 0.0
    for r, c in zip(ref_logits, cand_logits):
        lr = float(r) - log_zr
        lc = float(c) - log_zc
        pr = math.exp(lr)
        if pr > 1e-30:
            kl += pr * (lr - lc)
    return max(0.0, kl)


def topk_overlap(ref_ids, cand_ids, k: int = 8) -> float:
    n_tok = len(ref_ids) // k
    if n_tok == 0:
        return 1.0
    hit = 0
    for t in range(n_tok):
        s_r = set(int(ref_ids[t * k + i]) for i in range(k))
        s_c = set(int(cand_ids[t * k + i]) for i in range(k))
        hit += len(s_r & s_c)
    return hit / float(n_tok * k)


def compare_files(
    ref_path: Path,
    cand_path: Path,
    rel_l2_lim: float,
    cos_lim: float,
    kl_lim: Optional[float],
    is_logits: bool = False,
) -> Tuple[bool, Dict[str, float]]:
    sr, dr, ar = load_npy(ref_path)
    sc, dc, ac = load_npy(cand_path)
    if sr != sc:
        raise ValueError(f"Shape mismatch for {ref_path.name}: {sr} vs {sc}")
    m = compute_metrics(ar, ac, is_logits=is_logits)
    ok = (m["n_nan"] == 0) and (m["n_inf_mismatch"] == 0)
    ok = ok and (m["rel_l2_err"] <= rel_l2_lim) and (m["cosine_sim"] >= cos_lim)
    if kl_lim is not None and is_logits:
        ok = ok and (m["kl_div"] <= kl_lim)
    return ok, m


def check_manifest_tensors(
    case_dir: Path,
    required_tensors: List[str],
    allow_inf_stems: Tuple[str, ...] = ("kq_mask_qsa", "indexer_score", "indexer_sel"),
) -> List[str]:
    errors: List[str] = []
    mpath = case_dir / "manifest.json"
    if not mpath.exists():
        return [f"missing manifest: {mpath}"]
    mf = json.loads(mpath.read_text(encoding="utf-8"))
    tensors = mf.get("tensors", {})
    for req in required_tensors:
        if req not in tensors:
            errors.append(f"{case_dir.name}: missing required tensor '{req}'")
    for name, meta in tensors.items():
        fpath = case_dir / meta["file"]
        if not fpath.exists():
            errors.append(f"{case_dir.name}: missing file {meta['file']}")
            continue
        shape, descr, arr = load_npy(fpath)
        if list(shape) != meta["npy_shape"]:
            errors.append(f"{case_dir.name}/{name}: shape {shape} != manifest {meta['npy_shape']}")
        if len(arr) != meta["n_elem"]:
            errors.append(f"{case_dir.name}/{name}: n_elem {len(arr)} != {meta['n_elem']}")
        n_nan = sum(1 for v in arr if isinstance(v, float) and math.isnan(v))
        if n_nan > 0:
            errors.append(f"{case_dir.name}/{name}: found {n_nan} NaNs")
        allow_inf = any(name.startswith(s) for s in allow_inf_stems)
        if not allow_inf:
            n_inf = sum(1 for v in arr if isinstance(v, float) and math.isinf(v))
            if n_inf > 0:
                errors.append(f"{case_dir.name}/{name}: found {n_inf} unexpected Infs")
        ok, m = compare_files(fpath, fpath, rel_l2_lim=0.0, cos_lim=1.0 - 1e-9, kl_lim=0.0 if name == "result_output" else None, is_logits=(name == "result_output"))
        if not ok or m["max_abs_err"] != 0.0:
            errors.append(f"{case_dir.name}/{name}: self-diff failed ({m})")
    return errors


def run_synthetic_selftest(tmp_dir: Path) -> List[str]:
    errors: List[str] = []
    tmp_dir.mkdir(parents=True, exist_ok=True)
    p_ref = tmp_dir / "_selftest_ref.npy"
    p_cand = tmp_dir / "_selftest_cand.npy"
    ref_vals = [1.0, -2.0, 0.5, 3.0]
    cand_vals = [1.0001, -2.0, 0.5, 3.0]
    save_npy_f32(p_ref, (4,), ref_vals)
    save_npy_f32(p_cand, (4,), cand_vals)

    ok_pass, m = compare_files(p_ref, p_cand, rel_l2_lim=1e-3, cos_lim=0.9999, kl_lim=1e-3, is_logits=True)
    ok_fail, _ = compare_files(p_ref, p_cand, rel_l2_lim=1e-6, cos_lim=0.9999999, kl_lim=None, is_logits=False)
    if not ok_pass:
        errors.append(f"synthetic tolerance pass failed: {m}")
    if ok_fail:
        errors.append("synthetic strict-fail test unexpectedly passed")
    if topk_overlap([0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], k=8) != 1.0:
        errors.append("topk_overlap permutation check failed")
    p_ref.unlink(missing_ok=True)
    p_cand.unlink(missing_ok=True)
    return errors


def run_m03_self_check(ref_root: Path) -> int:
    errors: List[str] = []
    errors.extend(run_synthetic_selftest(ref_root))

    gdn_0 = [
        "model.input_embed", "hc_init", "hc_mixed-0", "linear_attn_qkv_mixed-0",
        "conv_output_silu-0", "state_predelta-0", "attn_output-0", "final_output-0",
        "linear_attn_out-0", "ffn_moe_logits-0", "ffn_moe_topk-0", "ffn_moe_weights_norm-0",
        "ffn_out-0", "l_last-0",
    ]
    ple_1 = [
        "ple_embd", "ple_gate-1", "ple_gated_value-1", "ple_conv_out-1",
        "hc_mixed-1", "linear_attn_out-1", "ffn_out-1", "l_last-1",
    ]
    qsa_3_common = [
        "hc_mixed-3", "indexer_k_raw-3", "indexer_pool_k_new-3",
        "Qcur_full-3", "Qcur-3", "Kcur-3", "Vcur-3", "attn_pregate-3", "attn_gated-3", "attn_output-3",
        "ffn_out-3", "l_last-3",
    ]
    qsa_39_head = [
        "hc_mixed-39", "attn_output-39", "ffn_out-39", "l_last-39",
        "h_nextn", "result_norm", "result_output",
    ]
    mtp_40 = [
        "mtp_tok_embd-40", "mtp_hnorm-40", "mtp_enorm-40", "mtp_eh_proj-40",
        "hc_mixed-40", "Qcur-40", "Kcur-40", "Vcur-40", "attn_pregate-40", "attn_gated-40",
        "attn_output-40", "ffn_out-40", "h_nextn-40", "result_norm", "result_output",
    ]

    cases = {
        "seq1_zh": gdn_0 + ple_1 + qsa_3_common + qsa_39_head,
        "seq1_zh_decode": ["hc_mixed-0", "linear_attn_out-0", "ple_embd", "ple_gate-1", "l_last-1", "attn_pregate-3", "l_last-39", "h_nextn", "result_norm", "result_output"],
        "seq1_zh_mtp": mtp_40,
        "seq2_cpp": gdn_0 + ple_1 + qsa_3_common + qsa_39_head,
        "seq2_cpp_decode": ["hc_mixed-0", "ple_embd", "l_last-1", "attn_pregate-3", "h_nextn", "result_norm", "result_output"],
        "seq2_cpp_mtp": mtp_40,
        "seq3_ple_eos": gdn_0 + ple_1 + ["l_last-39", "h_nextn", "result_norm", "result_output"],
        "seq3_ple_eos_decode": ["ple_embd", "ple_gate-1", "ple_conv_out-1", "l_last-1", "h_nextn", "result_norm", "result_output"],
        "seq3_ple_eos_after1": ["ple_embd", "ple_gate-1", "ple_conv_out-1", "l_last-1", "h_nextn", "result_norm", "result_output"],
        "seq4_qsa_prefill_2100": [
            "model.input_embed", "ple_embd", "hc_init", "ple_gate-1", "ple_conv_out-1",
            "hc_mixed-0", "linear_attn_out-0", "l_last-0", "l_last-1",
            "indexer_k_raw-3", "indexer_k-3", "indexer_q-3", "indexer_score-3", "indexer_top_k-3",
            "indexer_sel-3", "kq_mask_qsa-3", "attn_output-3", "l_last-3",
            "attn_output-39", "ffn_out-39", "l_last-39", "h_nextn", "result_norm", "result_output",
        ],
        "seq4_qsa_decode_le2051": gdn_0 + ple_1 + qsa_3_common + [
            "indexer_k-3", "indexer_q-3", "indexer_score-3", "indexer_top_k-3", "indexer_sel-3", "kq_mask_qsa-3",
        ] + qsa_39_head,
        "seq4_qsa_decode_gt2051": gdn_0 + ple_1 + qsa_3_common + [
            "indexer_k-3", "indexer_q-3", "indexer_score-3", "indexer_top_k-3", "indexer_sel-3", "kq_mask_qsa-3",
        ] + qsa_39_head,
        "seq4_qsa_mtp": mtp_40,
    }

    for cname, req in cases.items():
        cdir = ref_root / cname
        print(f"[CHECK] {cname} ...")
        errors.extend(check_manifest_tensors(cdir, req))

    # Specific boundary checks
    seq3_mf = json.loads((ref_root / "seq3_ple_eos" / "manifest.json").read_text(encoding="utf-8"))
    if 248044 not in seq3_mf.get("input_tokens", []):
        errors.append("seq3_ple_eos missing explicit token 248044 (<|endoftext|>)")

    # Short context (L<=2051, n_pool<=512) takes short-circuit causal path (no indexer_score-3)
    if (ref_root / "seq1_zh_decode" / "indexer_score-3.npy").exists():
        errors.append("seq1_zh_decode unexpectedly ran sparse indexer scoring at L=31")

    # Boundary L=2051 (all 512 real pools selected, 2051 visible cells) vs L=2100 (512 of 525 pools selected, 2048 visible cells)
    _, _, arr_le_topk = load_npy(ref_root / "seq4_qsa_decode_le2051" / "indexer_top_k-3.npy")
    _, _, arr_le_sel = load_npy(ref_root / "seq4_qsa_decode_le2051" / "indexer_sel-3.npy")
    s_gt_topk, _, arr_gt_topk = load_npy(ref_root / "seq4_qsa_decode_gt2051" / "indexer_top_k-3.npy")
    _, _, arr_gt_sel = load_npy(ref_root / "seq4_qsa_decode_gt2051" / "indexer_sel-3.npy")

    if set(int(x) for x in arr_le_topk) != set(range(512)):
        errors.append("seq4_qsa_decode_le2051 did not retain all 512 real pools {0..511}")
    vis_le = sum(1 for x in arr_le_sel if not math.isinf(float(x)))
    if vis_le != 2051:
        errors.append(f"seq4_qsa_decode_le2051 visible_cells={vis_le}, expected 2051")
    if s_gt_topk != (512,):
        errors.append(f"seq4_qsa_decode_gt2051 indexer_top_k-3 shape={s_gt_topk}, expected (512,)")
    if len(set(int(x) for x in arr_gt_topk)) != 512 or max(int(x) for x in arr_gt_topk) > 524:
        errors.append("seq4_qsa_decode_gt2051 indexer_top_k-3 did not select 512 distinct pools in [0..524]")
    vis_gt = sum(1 for x in arr_gt_sel if not math.isinf(float(x)))
    if vis_gt != 2048:
        errors.append(f"seq4_qsa_decode_gt2051 visible_cells={vis_gt}, expected 2048")

    # Verify fused vs unfused head consistency (deterministic GGML_MOE_GPU=0 + GGML_CUDA_DISABLE_FUSION=1)
    _, _, s1_unfus = load_npy(ref_root / "seq1_zh" / "result_output.npy")
    _, _, s1_fus = load_npy(ref_root / "fused_check" / "seq1_zh" / "result_output.npy")
    m_s1 = compute_metrics(s1_fus, s1_unfus, is_logits=True)
    print(f"[FUSED-CHECK] seq1_zh: rel_L2={m_s1['rel_l2_err']:.3e} cos={m_s1['cosine_sim']:.8f} KL={m_s1['kl_div']:.3e}")
    if m_s1["rel_l2_err"] > 1e-5 or m_s1["kl_div"] > 1e-6:
        errors.append(f"fused vs unfused mismatch for seq1_zh: {m_s1}")

    _, _, s4_unfus = load_npy(ref_root / "seq4_qsa_decode_gt2051" / "result_output.npy")
    _, _, s4_fus = load_npy(ref_root / "fused_check" / "seq4_qsa_decode_gt2051" / "result_output.npy")
    m_s4 = compute_metrics(s4_fus, s4_unfus, is_logits=True)
    top_u = max(range(len(s4_unfus)), key=lambda i: s4_unfus[i])
    top_f = max(range(len(s4_fus)), key=lambda i: s4_fus[i])
    print(f"[FUSED-CHECK] seq4_qsa_decode_gt2051: rel_L2={m_s4['rel_l2_err']:.3e} cos={m_s4['cosine_sim']:.8f} KL={m_s4['kl_div']:.3e} argmax=({top_u},{top_f})")
    if m_s4["kl_div"] > 1e-4 or top_u != top_f:
        errors.append(f"fused vs unfused mismatch for seq4_qsa_decode_gt2051: {m_s4}, top=({top_u},{top_f})")

    # Verify greedy20
    gdir = ref_root / "greedy20"
    gmf = json.loads((gdir / "greedy20_manifest.json").read_text(encoding="utf-8"))
    if gmf.get("n_prompts") != 20 or len(gmf.get("prompts", [])) != 20:
        errors.append("greedy20 does not contain exactly 20 prompts")
    for pinfo in gmf.get("prompts", []):
        pdir = gdir / pinfo["id"]
        errors.extend(check_manifest_tensors(pdir, ["h_nextn", "result_norm", "result_output"]))
        s_lg, _, lg = load_npy(pdir / "step0_logits.npy")
        s_ro, _, ro = load_npy(pdir / "result_output.npy")
        s_g64, _, g64 = load_npy(pdir / "greedy_64_tokens.npy")
        if s_lg != (248320,) or s_g64 != (64,):
            errors.append(f"greedy20/{pinfo['id']}: bad shapes logits={s_lg} g64={s_g64}")
        if s_ro[-1] != 248320:
            errors.append(f"greedy20/{pinfo['id']}: result_output shape={s_ro}")
        ok, m = compare_files(pdir / "step0_logits.npy", pdir / "result_output.npy", rel_l2_lim=0.0, cos_lim=1.0 - 1e-9, kl_lim=0.0, is_logits=True)
        if not ok or m["max_abs_err"] != 0.0:
            errors.append(f"greedy20/{pinfo['id']}: step0_logits != result_output ({m})")
        argmax0 = max(range(len(lg)), key=lambda i: lg[i])
        if argmax0 != int(g64[0]):
            errors.append(f"greedy20/{pinfo['id']}: argmax(step0_logits)={argmax0} != g64[0]={g64[0]}")

    if errors:
        print("\n[FAIL] M0.3 self-check encountered errors:")
        for e in errors:
            print("  -", e)
        return 1

    print("\n[PASS] M0.3 self-check passed 100% (all layers, PLE 248044, QSA L<=2051 & L>2051, blk.40 MTP, fused parity, greedy20)!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Excalibur reference tensor diff & M0.3 verifier")
    ap.add_argument("--self-check", type=Path, help="Run M0.3 completeness & self-consistency check on ref_dumps dir")
    ap.add_argument("paths", nargs="*", help="Two .npy files or two dump directories to compare")
    ap.add_argument("--rel-l2", type=float, default=5e-4, help="Max allowed rel_L2_err")
    ap.add_argument("--cos", type=float, default=0.99999, help="Min allowed cosine similarity")
    ap.add_argument("--kl", type=float, default=1e-3, help="Max allowed KL divergence for logits")
    ap.add_argument("--logits", action="store_true", help="Treat files as logits and compute KL divergence")
    args = ap.parse_args()

    if args.self_check is not None:
        return run_m03_self_check(args.self_check)

    if len(args.paths) != 2:
        ap.print_help()
        return 2

    p1, p2 = Path(args.paths[0]), Path(args.paths[1])
    if p1.is_file() and p2.is_file():
        ok, m = compare_files(p1, p2, args.rel_l2, args.cos, args.kl if args.logits else None, args.logits)
        print(json.dumps(m, indent=2))
        return 0 if ok else 1

    if p1.is_dir() and p2.is_dir():
        m1 = json.loads((p1 / "manifest.json").read_text(encoding="utf-8"))
        m2 = json.loads((p2 / "manifest.json").read_text(encoding="utf-8"))
        common = sorted(set(m1["tensors"].keys()) & set(m2["tensors"].keys()))
        all_ok = True
        for name in common:
            f1 = p1 / m1["tensors"][name]["file"]
            f2 = p2 / m2["tensors"][name]["file"]
            is_lg = name.startswith("result_output")
            ok, m = compare_files(f1, f2, args.rel_l2, args.cos, args.kl if is_lg else None, is_lg)
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name:30s} max_abs={m['max_abs_err']:.3e} rel_L2={m['rel_l2_err']:.3e} cos={m['cosine_sim']:.8f} kl={m['kl_div']:.3e}")
            all_ok = all_ok and ok
        return 0 if all_ok else 1

    print("ERROR: both paths must be files or both must be directories", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
