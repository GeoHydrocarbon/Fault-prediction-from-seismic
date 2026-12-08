import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import time
import numpy as np
import torch

from core.segy_io_utils import detect_segy_geometry, read_segy_subvolume, write_segy_like_source
from core.model_resunet3d import load_fault_model, preprocess_seismic_for_dl, predict_3d_sliding_tta
from core.physics_ops import (
    run_tiled_fesof,
    run_tiled_marr_pca,
    run_tiled_sharp_osv_3d,
    run_tiled_multiscale_curvature_3d,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Standalone 3D High-Resolution Seismic Fault & Fracture Prediction (v4+ & v5)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--raw_sgy", type=str, required=True, help="Path to input 3D raw post-stack seismic SEG-Y")
    p.add_argument("--fef_sgy", type=str, default=None, help="Optional: pre-computed fault-enhancing filtered SEG-Y (if omitted, GPU FESOF runs automatically for OSV)")
    p.add_argument("--out_dir", type=str, default="./output_sgy", help="Output directory for predicted SEG-Y volumes")
    p.add_argument("--prefix", type=str, default="pred", help="Filename prefix for exported SEG-Y files")
    p.add_argument(
        "--products",
        nargs="+",
        default=["v4plus", "v5"],
        choices=["v4plus", "v5", "dl_v4", "dl_v3", "dl_25hz", "osv", "curv"],
        help="Which products to compute & export",
    )
    p.add_argument("--il_range", nargs=2, type=int, default=None, metavar=("IL_MIN", "IL_MAX"), help="Optional inline range to crop")
    p.add_argument("--xl_range", nargs=2, type=int, default=None, metavar=("XL_MIN", "XL_MAX"), help="Optional xline range to crop")
    p.add_argument("--il_byte", type=int, default=None, help="Optional SEG-Y inline header byte (auto-detected if omitted)")
    p.add_argument("--xl_byte", type=int, default=None, help="Optional SEG-Y xline header byte (auto-detected if omitted)")
    p.add_argument("--halo", type=int, default=24, help="Spatial boundary halo (traces) for seamless prediction")
    p.add_argument("--patch", type=int, default=128, help="3D sliding window patch size for DL")
    p.add_argument("--stride", type=int, default=64, help="3D sliding window stride for DL")
    p.add_argument("--no_tta", action="store_true", help="Disable 4x horizontal TTA for ~4x faster DL inference")
    p.add_argument("--fast_no_osv", action="store_true", help="Skip 3D OSV (v4plus falls back to dl_v4; v5 uses dl_v3 + curv)")
    p.add_argument("--models_dir", type=str, default=None, help="Directory containing .pt checkpoints (defaults to ./models next to this script)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Compute device")
    return p.parse_args()


def main():
    t_start = time.time()
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = args.models_dir or os.path.join(script_dir, "models")
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 78)
    print(" 3D Seismic Fault & Fracture Prediction Deployment Pipeline (v4+ & v5)")
    print(f" Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    print("=" * 78)

    # 1. Inspect input SEG-Y automatically
    geom = detect_segy_geometry(args.raw_sgy, il_byte=args.il_byte, xl_byte=args.xl_byte)
    print(
        f"[SEG-Y] {os.path.basename(args.raw_sgy)} | IL {geom['il_min']}-{geom['il_max']} ({geom['n_il']}) x "
        f"XL {geom['xl_min']}-{geom['xl_max']} ({geom['n_xl']}) x TWT {geom['t0_ms']:.0f}-{geom['t1_ms']:.0f}ms "
        f"(dt={geom['dt_ms']}ms, ns={geom['ns']}) | bytes=({geom['il_byte']},{geom['xl_byte']}) | regular={geom['is_regular_il_major']}"
    )

    u_il, u_xl = geom["u_il"], geom["u_xl"]
    if args.il_range is not None:
        il_idx_target = np.where((u_il >= args.il_range[0]) & (u_il <= args.il_range[1]))[0]
    else:
        il_idx_target = np.arange(len(u_il))
    if args.xl_range is not None:
        xl_idx_target = np.where((u_xl >= args.xl_range[0]) & (u_xl <= args.xl_range[1]))[0]
    else:
        xl_idx_target = np.arange(len(u_xl))

    if len(il_idx_target) == 0 or len(xl_idx_target) == 0:
        raise ValueError("Selected --il_range / --xl_range has 0 traces inside this SEG-Y!")

    # Compute padded index range (clamped to survey boundary)
    i0_t, i1_t = int(il_idx_target[0]), int(il_idx_target[-1])
    j0_t, j1_t = int(xl_idx_target[0]), int(xl_idx_target[-1])
    i0_p = max(0, i0_t - args.halo)
    i1_p = min(len(u_il) - 1, i1_t + args.halo)
    j0_p = max(0, j0_t - args.halo)
    j1_p = min(len(u_xl) - 1, j1_t + args.halo)

    halo_i0, halo_i1 = i0_t - i0_p, i1_p - i1_t
    halo_x0, halo_x1 = j0_t - j0_p, j1_p - j1_t

    il_idx_pad = np.arange(i0_p, i1_p + 1)
    xl_idx_pad = np.arange(j0_p, j1_p + 1)
    n_il_t, n_xl_t = len(il_idx_target), len(xl_idx_target)
    tag_box = f"IL{u_il[i0_t]}-{u_il[i1_t]}_XL{u_xl[j0_t]}-{u_xl[j1_t]}"
    print(f"[TARGET] {tag_box} ({n_il_t} x {n_xl_t} x {geom['ns']}), padded={len(il_idx_pad)}x{len(xl_idx_pad)} (halos i={halo_i0}/{halo_i1}, x={halo_x0}/{halo_x1})")

    # 2. Read raw seismic padded block
    t0 = time.time()
    vol_raw_pad, tr_grid_pad = read_segy_subvolume(geom, il_idx_pad, xl_idx_pad)
    tr_grid_target = tr_grid_pad[halo_i0 : halo_i0 + n_il_t, halo_x0 : halo_x0 + n_xl_t]
    live_target = np.std(vol_raw_pad[halo_i0 : halo_i0 + n_il_t, halo_x0 : halo_x0 + n_xl_t, :], axis=-1) > 1e-6
    print(f"[READ] Loaded raw seismic in {time.time() - t0:.1f} s (live traces={int(live_target.sum())}/{n_il_t*n_xl_t}).")

    prods = set(args.products)
    need_dl_v4 = bool(prods & {"v4plus", "dl_v4"})
    need_dl_v3 = bool(prods & {"v5", "dl_v3"})
    need_dl_25 = ("dl_25hz" in prods)
    need_curv = bool(prods & {"v5", "curv"})
    need_osv = (not args.fast_no_osv) and bool(prods & {"v4plus", "v5", "osv"})

    # 3. 3D Multi-Scale Curvature (Curv-MS)
    curv_int = None
    if need_curv:
        curv_int = run_tiled_multiscale_curvature_3d(vol_raw_pad, halo_i0, halo_i1, halo_x0, halo_x1, device)

    # 4. Deep Learning 3D Attention-ResUNet models
    dl_v4_int = dl_v3_int = dl_25_int = None
    if need_dl_v4 or need_dl_v3 or need_dl_25:
        t_dl = time.time()
        raw_norm = preprocess_seismic_for_dl(vol_raw_pad, device)
        use_tta = not args.no_tta

        def run_one_dl(ckpt_file: str, label: str):
            ckpt_path = os.path.join(models_dir, ckpt_file)
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Missing model weights: {ckpt_path}")
            t1 = time.time()
            print(f"  [{label}] Loading {ckpt_file} & running 3D sliding inference (TTA={'4x' if use_tta else '1x'})...")
            m = load_fault_model(ckpt_path, device)
            pred_pad = predict_3d_sliding_tta(m, raw_norm, device, patch=args.patch, stride=args.stride, use_tta=use_tta)
            pred_int = np.ascontiguousarray(pred_pad[halo_i0 : halo_i0 + n_il_t, halo_x0 : halo_x0 + n_xl_t, :]).astype(np.float16)
            del pred_pad, m
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [{label}] Done in {time.time() - t1:.1f} s.")
            return pred_int

        if need_dl_v4:
            dl_v4_int = run_one_dl("jiyang_fault_resunet3d_v4_prior_best.pt", "DL-v4")
        if need_dl_v3:
            dl_v3_int = run_one_dl("jiyang_fault_resunet3d_best.pt", "DL-v3")
        if need_dl_25:
            dl_25_int = run_one_dl("ablation_25hz_ricker_best.pt", "DL-25Hz")
        del raw_norm
        print(f"[DL] All requested 3D DL models finished in {time.time() - t_dl:.1f} s.")

    # 5. Physics 3D OSV (uses --fef_sgy if provided, else runs GPU FESOF automatically!)
    osv_int = None
    if need_osv:
        if args.fef_sgy is not None:
            print(f"[OSV] Reading pre-computed FEF volume: {args.fef_sgy}")
            geom_fef = detect_segy_geometry(args.fef_sgy, il_byte=args.il_byte, xl_byte=args.xl_byte)
            vol_fef_pad, _ = read_segy_subvolume(geom_fef, il_idx_pad, xl_idx_pad)
        else:
            print("[OSV] No --fef_sgy supplied -> running built-in GPU FESOF fault-enhancing filter...")
            vol_fef_pad = run_tiled_fesof(vol_raw_pad, device)
        del vol_raw_pad
        attr_sharp = run_tiled_marr_pca(vol_fef_pad, dt_s=geom["dt_ms"] / 1000.0, device=device)
        del vol_fef_pad
        osv_int = run_tiled_sharp_osv_3d(attr_sharp, halo_i0, halo_i1, halo_x0, halo_x1, device)
        del attr_sharp
    else:
        del vol_raw_pad

    # 6. Assemble & Write Requested SEG-Y Volumes
    def save_prod(arr32: np.ndarray, prod_name: str):
        arr32 = np.clip(arr32, 0.0, 1.0).astype(np.float32)
        arr32[~live_target] = 0.0
        out_fp = os.path.join(args.out_dir, f"{args.prefix}_{prod_name}_{tag_box}.sgy")
        t_w = time.time()
        n_wr = write_segy_like_source(out_fp, arr32, geom, tr_grid_target)
        print(f"[SAVED] {out_fp} ({os.path.getsize(out_fp)/1e6:.1f} MB, {n_wr} traces, {time.time()-t_w:.1f}s)")

    if "v4plus" in prods:
        if osv_int is not None:
            v4p = 1.0 - (1.0 - dl_v4_int.astype(np.float32)) * (1.0 - 0.55 * osv_int.astype(np.float32))
        else:
            v4p = dl_v4_int.astype(np.float32)
        save_prod(v4p, "v4plus_engineering_fault")
        del v4p

    if "v5" in prods:
        if osv_int is not None:
            v5 = 1.0 - (1.0 - dl_v3_int.astype(np.float32)) * (1.0 - 0.50 * osv_int.astype(np.float32)) * (1.0 - 0.45 * curv_int.astype(np.float32))
        else:
            v5 = 1.0 - (1.0 - dl_v3_int.astype(np.float32)) * (1.0 - 0.45 * curv_int.astype(np.float32))
        save_prod(v5, "v5_reservoir_fracture")
        del v5

    if "dl_v4" in prods:
        save_prod(dl_v4_int.astype(np.float32), "dl_v4_only")
    if "dl_v3" in prods:
        save_prod(dl_v3_int.astype(np.float32), "dl_v3_only")
    if "dl_25hz" in prods:
        save_prod(dl_25_int.astype(np.float32), "dl_25hz_only")
    if "osv" in prods and osv_int is not None:
        save_prod(osv_int.astype(np.float32), "osv_3d_only")
    if "curv" in prods and curv_int is not None:
        save_prod(curv_int.astype(np.float32), "curv_ms_only")

    print(f"\n[ALL DONE] Total elapsed: {(time.time() - t_start)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
