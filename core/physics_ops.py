import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
import numpy as np
import torch
import torch.nn.functional as F

from .model_resunet3d import apply_agc


# ==============================================================================
# Common Tiling & Separable 3D Convolution Helpers
# ==============================================================================
def make_1d_taper(length: int, ov_left: int, ov_right: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if ov_left > 0:
        w[:ov_left] = 0.5 * (1.0 - np.cos(np.pi * (np.arange(ov_left, dtype=np.float32) + 0.5) / float(ov_left)))
    if ov_right > 0:
        w[-ov_right:] = 0.5 * (1.0 + np.cos(np.pi * (np.arange(ov_right, dtype=np.float32) + 0.5) / float(ov_right)))
    return w


def generate_tile_ranges(total: int, core: int, halo: int):
    ranges = []
    s = 0
    while s < total:
        e = min(s + core, total)
        ts = max(0, s - halo)
        te = min(total, e + halo)
        ranges.append((s, e, ts, te))
        s = e
    return ranges


def gaussian_kernel_1d(sigma: float, order: int, device: torch.device, truncate: float = 3.0) -> torch.Tensor:
    radius = max(1, int(round(truncate * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    if sigma <= 0:
        k = torch.ones(1, dtype=torch.float32, device=device)
        return k
    g = torch.exp(-0.5 * (x / sigma) ** 2)
    g = g / g.sum()
    if order == 0:
        return g
    elif order == 1:
        return -(x / (sigma ** 2)) * g
    raise ValueError("Only order 0 and 1 supported")


def sep_conv3d(vol: torch.Tensor, kx: torch.Tensor, ky: torch.Tensor, kz: torch.Tensor) -> torch.Tensor:
    x = vol
    if kx.numel() > 1:
        p = kx.numel() // 2
        x = F.pad(x, (0, 0, 0, 0, p, p), mode="replicate")
        x = F.conv3d(x, kx.view(1, 1, -1, 1, 1))
    if ky.numel() > 1:
        p = ky.numel() // 2
        x = F.pad(x, (0, 0, p, p, 0, 0), mode="replicate")
        x = F.conv3d(x, ky.view(1, 1, 1, -1, 1))
    if kz.numel() > 1:
        p = kz.numel() // 2
        x = F.pad(x, (p, p, 0, 0, 0, 0), mode="replicate")
        x = F.conv3d(x, kz.view(1, 1, 1, 1, -1))
    return x


@torch.no_grad()
def sample_time_cubic(src: torch.Tensor, t_sample: torch.Tensor) -> torch.Tensor:
    NT = src.shape[-1]
    t_c = t_sample.clamp(0.0, float(NT - 1) - 1e-4)
    i1 = t_c.long()
    u = t_c - i1.float()
    i0 = (i1 - 1).clamp(0, NT - 1)
    i2 = (i1 + 1).clamp(0, NT - 1)
    i3 = (i1 + 2).clamp(0, NT - 1)
    p0 = torch.gather(src, dim=2, index=i0)
    p1 = torch.gather(src, dim=2, index=i1)
    p2 = torch.gather(src, dim=2, index=i2)
    p3 = torch.gather(src, dim=2, index=i3)
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


@torch.no_grad()
def bilinear_sample_xy(vol_flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, NI: int, NX: int, NT: int) -> torch.Tensor:
    xc = x.clamp(0.0, float(NI - 1) - 1e-4)
    yc = y.clamp(0.0, float(NX - 1) - 1e-4)
    zi = z.round().long().clamp(0, NT - 1)
    x0, y0 = xc.long(), yc.long()
    wx, wy = xc - x0.float(), yc - y0.float()
    x1, y1 = x0 + 1, y0 + 1
    v00 = vol_flat[(x0 * NX + y0) * NT + zi]
    v10 = vol_flat[(x1 * NX + y0) * NT + zi]
    v01 = vol_flat[(x0 * NX + y1) * NT + zi]
    v11 = vol_flat[(x1 * NX + y1) * NT + zi]
    return (1.0 - wx) * ((1.0 - wy) * v00 + wy * v01) + wx * ((1.0 - wy) * v10 + wy * v11)


# ==============================================================================
# 1. Gradient Structure Tensor 3D Structural Dip
# ==============================================================================
@torch.no_grad()
def estimate_3d_dip_gst(
    vol_t: torch.Tensor,
    sigma_g=(1.0, 1.0, 1.0),
    sigma_s=(2.0, 2.0, 4.0),
    max_dip: float = 3.0,
):
    device = vol_t.device
    x = vol_t[None, None]
    gx_k0, gy_k0, gz_k0 = [gaussian_kernel_1d(s, 0, device) for s in sigma_g]
    gx_k1, gy_k1, gz_k1 = [gaussian_kernel_1d(s, 1, device) for s in sigma_g]

    gx = sep_conv3d(x, gx_k1, gy_k0, gz_k0)
    gy = sep_conv3d(x, gx_k0, gy_k1, gz_k0)
    gz = sep_conv3d(x, gx_k0, gy_k0, gz_k1)

    sx, sy, sz = [gaussian_kernel_1d(s, 0, device) for s in sigma_s]
    Jxx = sep_conv3d(gx * gx, sx, sy, sz)[0, 0]
    Jyy = sep_conv3d(gy * gy, sx, sy, sz)[0, 0]
    Jzz = sep_conv3d(gz * gz, sx, sy, sz)[0, 0]
    Jxy = sep_conv3d(gx * gy, sx, sy, sz)[0, 0]
    Jxz = sep_conv3d(gx * gz, sx, sy, sz)[0, 0]
    Jyz = sep_conv3d(gy * gz, sx, sy, sz)[0, 0]

    shape = vol_t.shape
    n = vol_t.numel()
    M = torch.stack([
        torch.stack([Jxx, Jxy, Jxz], dim=-1),
        torch.stack([Jxy, Jyy, Jyz], dim=-1),
        torch.stack([Jxz, Jyz, Jzz], dim=-1),
    ], dim=-2).reshape(n, 3, 3)

    px = torch.empty(n, dtype=torch.float32, device=device)
    py = torch.empty(n, dtype=torch.float32, device=device)

    chunk = 400_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        _, evecs = torch.linalg.eigh(M[s:e])
        v1 = evecs[:, :, 2]
        sgn = torch.where(v1[:, 2] < 0, -1.0, 1.0)
        ux = v1[:, 0] * sgn
        uy = v1[:, 1] * sgn
        uz = (v1[:, 2] * sgn).clamp(min=1e-4)
        px[s:e] = (-ux / uz).clamp(-max_dip, max_dip)
        py[s:e] = (-uy / uz).clamp(-max_dip, max_dip)

    return px.reshape(shape), py.reshape(shape)


# ==============================================================================
# 2. Phase 1: Fault-Enhancing Structure-Oriented Filter (FESOF, used if no --fef_sgy)
# ==============================================================================
@torch.no_grad()
def _dip_steered_cubic_sof(vol_t: torch.Tensor, px: torch.Tensor, py: torch.Tensor, radius: int = 5, sigma_spatial: float = 3.0, chunk_il: int = 32):
    NI, NX, NT = vol_t.shape
    device = vol_t.device
    vol_pad = F.pad(vol_t[None, None], (0, 0, radius, radius, radius, radius), mode="replicate")[0, 0]
    out = torch.empty_like(vol_t)
    t_grid = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :]
    offs = [(di, dj) for di in range(-radius, radius + 1) for dj in range(-radius, radius + 1)
            if di * di + dj * dj <= radius * radius + 0.5]
    for i0 in range(0, NI, chunk_il):
        i1 = min(i0 + chunk_il, NI)
        px_c, py_c = px[i0:i1], py[i0:i1]
        num = torch.zeros_like(vol_t[i0:i1])
        den = 0.0
        for di, dj in offs:
            w = float(np.exp(-0.5 * (di * di + dj * dj) / (sigma_spatial ** 2)))
            src = vol_pad[i0 + radius + di : i1 + radius + di, radius + dj : radius + NX + dj, :]
            nbr = src if (di == 0 and dj == 0) else sample_time_cubic(src, t_grid + di * px_c + dj * py_c)
            num += w * nbr
            den += w
        out[i0:i1] = num / den
    return out


@torch.no_grad()
def _compute_dip_steered_semblance(vol_t: torch.Tensor, px: torch.Tensor, py: torch.Tensor, radius: int = 2, hw_t: int = 5, chunk_il: int = 32):
    NI, NX, NT = vol_t.shape
    device = vol_t.device
    vol_pad = F.pad(vol_t[None, None], (0, 0, radius, radius, radius, radius), mode="replicate")[0, 0]
    semb = torch.empty_like(vol_t)
    t_grid = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :]
    v_len = 2 * hw_t + 1
    offs = [(di, dj) for di in range(-radius, radius + 1) for dj in range(-radius, radius + 1)
            if di * di + dj * dj <= radius * radius + 0.5]
    k_cnt = float(len(offs))
    eps_en = 0.005 * float(vol_t.var().item())
    for i0 in range(0, NI, chunk_il):
        i1 = min(i0 + chunk_il, NI)
        ci = i1 - i0
        px_c, py_c = px[i0:i1], py[i0:i1]
        s1 = torch.zeros((ci, NX, NT), dtype=torch.float32, device=device)
        s2 = torch.zeros((ci, NX, NT), dtype=torch.float32, device=device)
        for di, dj in offs:
            src = vol_pad[i0 + radius + di : i1 + radius + di, radius + dj : radius + NX + dj, :]
            v = src if (di == 0 and dj == 0) else sample_time_cubic(src, t_grid + di * px_c + dj * py_c)
            s1 += v
            s2 += v * v
        num = F.avg_pool1d(F.pad((s1 * s1).reshape(-1, 1, NT), (hw_t, hw_t), mode="replicate"), v_len, 1).reshape(ci, NX, NT)
        den = F.avg_pool1d(F.pad(s2.reshape(-1, 1, NT), (hw_t, hw_t), mode="replicate"), v_len, 1).reshape(ci, NX, NT)
        semb[i0:i1] = (num / (k_cnt * den + k_cnt * eps_en)).clamp(0.0, 1.0)
    return semb


@torch.no_grad()
def _coherence_snapping(sof_t: torch.Tensor, px: torch.Tensor, py: torch.Tensor, semb: torch.Tensor, snap_radius: int = 3, dist_penalty: float = 0.025, chunk_il: int = 32):
    NI, NX, NT = sof_t.shape
    device = sof_t.device
    r = snap_radius
    sof_pad = F.pad(sof_t[None, None], (0, 0, r, r, r, r), mode="replicate")[0, 0]
    semb_pad = F.pad(semb[None, None], (0, 0, r, r, r, r), mode="replicate")[0, 0]
    px_pad = F.pad(px[None, None], (0, 0, r, r, r, r), mode="replicate")[0, 0]
    py_pad = F.pad(py[None, None], (0, 0, r, r, r, r), mode="replicate")[0, 0]
    out = torch.empty_like(sof_t)
    t_grid = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :]
    offs = [(di, dj) for di in range(-r, r + 1) for dj in range(-r, r + 1) if di * di + dj * dj <= r * r + 0.5]
    for i0 in range(0, NI, chunk_il):
        i1 = min(i0 + chunk_il, NI)
        ci = i1 - i0
        px_c, py_c = px[i0:i1], py[i0:i1]
        scores = torch.empty((len(offs), ci, NX, NT), dtype=torch.float32, device=device)
        vals = torch.empty((len(offs), ci, NX, NT), dtype=torch.float32, device=device)
        for idx, (di, dj) in enumerate(offs):
            src_v = sof_pad[i0 + r + di : i1 + r + di, r + dj : r + NX + dj, :]
            src_h = semb_pad[i0 + r + di : i1 + r + di, r + dj : r + NX + dj, :]
            if di == 0 and dj == 0:
                vals[idx] = src_v
                scores[idx] = src_h
            else:
                t_approx = (t_grid + di * px_c + dj * py_c).round().long().clamp(0, NT - 1)
                px_n = torch.gather(px_pad[i0 + r + di : i1 + r + di, r + dj : r + NX + dj, :], 2, t_approx)
                py_n = torch.gather(py_pad[i0 + r + di : i1 + r + di, r + dj : r + NX + dj, :], 2, t_approx)
                t_s = t_grid + di * px_n + dj * py_n
                vals[idx] = sample_time_cubic(src_v, t_s)
                h_n = torch.gather(src_h, 2, t_s.round().long().clamp(0, NT - 1))
                scores[idx] = h_n - dist_penalty * float(di * di + dj * dj)
        best = scores.argmax(dim=0, keepdim=True)
        out[i0:i1] = torch.gather(vals, dim=0, index=best)[0]
    return out


@torch.no_grad()
def run_tiled_fesof(vol_raw: np.ndarray, device: torch.device) -> np.ndarray:
    t0 = time.time()
    NI, NX, NT = vol_raw.shape
    out = np.empty_like(vol_raw, dtype=np.float32)
    il_tiles = generate_tile_ranges(NI, core=128, halo=20)
    xl_tiles = generate_tile_ranges(NX, core=128, halo=20)
    tot = len(il_tiles) * len(xl_tiles)
    print(f"  [FESOF] Running GPU 3D fault-enhancing filter ({tot} tiles)...")
    k = 0
    for is0, ie0, tis, tie in il_tiles:
        for js0, je0, tjs, tje in xl_tiles:
            k += 1
            tile_t = torch.from_numpy(vol_raw[tis:tie, tjs:tje, :].astype(np.float32)).to(device)
            px, py = estimate_3d_dip_gst(tile_t, sigma_g=(1.0, 1.0, 1.0), sigma_s=(2.5, 2.5, 5.0))
            sof = _dip_steered_cubic_sof(tile_t, px, py, radius=5, sigma_spatial=3.0)
            px_b, py_b = estimate_3d_dip_gst(sof, sigma_g=(1.0, 1.0, 1.0), sigma_s=(2.0, 2.0, 4.0))
            semb = _compute_dip_steered_semblance(sof, px_b, py_b, radius=2, hw_t=5)
            fesof = _coherence_snapping(sof, px_b, py_b, semb, snap_radius=3, dist_penalty=0.025)
            out[is0:ie0, js0:je0, :] = fesof[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy()
            del tile_t, px, py, sof, px_b, py_b, semb, fesof
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(f"  [FESOF] Done in {time.time() - t0:.1f} s.")
    return out


# ==============================================================================
# 3. Marr-Wavelet Multiscale Adaptive PCA + 2D Hessian Ridge Focusing
# ==============================================================================
@torch.no_grad()
def _marr_wavelet_decompose(vol_t: torch.Tensor, peak_freqs_hz, dt_s: float):
    NI, NX, NT = vol_t.shape
    device = vol_t.device
    pad_t = min(64, max(NT // 2 - 1, 1))
    v_pad = F.pad(vol_t.reshape(-1, 1, NT), (pad_t, pad_t), mode="reflect").reshape(NI, NX, NT + 2 * pad_t)
    NT_p = v_pad.shape[-1]
    Vf = torch.fft.fft(v_pad, dim=-1)
    freqs = torch.fft.fftfreq(NT_p, d=dt_s, device=device)
    h_mult = torch.zeros_like(freqs)
    h_mult[freqs > 0] = 2.0
    h_mult[freqs == 0] = 1.0
    f_pos = freqs.clamp(min=0.0)
    results = {}
    for fm in peak_freqs_hz:
        u = f_pos / float(fm)
        psi = torch.where(freqs > 0, (u * u) * torch.exp(1.0 - u * u), torch.zeros_like(u))
        analytic = torch.fft.ifft(Vf * (psi * h_mult)[None, None, :], dim=-1)[:, :, pad_t : pad_t + NT]
        br, bi = analytic.real.contiguous(), analytic.imag.contiguous()
        env = torch.sqrt(br * br + bi * bi + 1e-8)
        results[fm] = (br, env, br / env, bi / env)
    return results


@torch.no_grad()
def _dip_steered_sharp_edges(vol_t: torch.Tensor, px: torch.Tensor, py: torch.Tensor, hw_t: int = 8, chunk_il: int = 32):
    NI, NX, NT = vol_t.shape
    device = vol_t.device
    vol_pad = F.pad(vol_t[None, None], (0, 0, 1, 1, 1, 1), mode="replicate")[0, 0]
    t_grid = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :]
    v_len = 2 * hw_t + 1
    offs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    off_map = {o: idx for idx, o in enumerate(offs)}
    disc_semb = torch.empty_like(vol_t)
    edge_sobel = torch.empty_like(vol_t)
    eps_en = 0.005 * float(vol_t.var().item())
    for i0 in range(0, NI, chunk_il):
        i1 = min(i0 + chunk_il, NI)
        ci = i1 - i0
        px_c, py_c = px[i0:i1], py[i0:i1]
        G = torch.empty((9, ci, NX, NT), dtype=torch.float32, device=device)
        for idx, (di, dj) in enumerate(offs):
            src = vol_pad[i0 + 1 + di : i1 + 1 + di, 1 + dj : 1 + NX + dj, :]
            G[idx] = src if (di == 0 and dj == 0) else sample_time_cubic(src, t_grid + di * px_c + dj * py_c)
        s1 = G.sum(dim=0)
        s2 = (G * G).sum(dim=0)
        num = F.avg_pool1d(F.pad((s1 * s1).reshape(-1, 1, NT), (hw_t, hw_t), mode="replicate"), v_len, 1).reshape(ci, NX, NT)
        den = F.avg_pool1d(F.pad(s2.reshape(-1, 1, NT), (hw_t, hw_t), mode="replicate"), v_len, 1).reshape(ci, NX, NT)
        disc_semb[i0:i1] = (1.0 - num / (9.0 * den + 9.0 * eps_en)).clamp(0.0, 1.0)
        gx_d = ((G[off_map[(1, -1)]] + 2.0 * G[off_map[(1, 0)]] + G[off_map[(1, 1)]]) -
                (G[off_map[(-1, -1)]] + 2.0 * G[off_map[(-1, 0)]] + G[off_map[(-1, 1)]])) / 8.0
        gy_d = ((G[off_map[(-1, 1)]] + 2.0 * G[off_map[(0, 1)]] + G[off_map[(1, 1)]]) -
                (G[off_map[(-1, -1)]] + 2.0 * G[off_map[(0, -1)]] + G[off_map[(1, -1)]])) / 8.0
        g_win = F.avg_pool1d(F.pad((gx_d * gx_d + gy_d * gy_d).reshape(-1, 1, NT), (hw_t, hw_t), mode="replicate"), v_len, 1).reshape(ci, NX, NT)
        edge_sobel[i0:i1] = torch.sqrt(g_win / (den / 9.0 + eps_en)).clamp(0.0, 2.0)
    return disc_semb, edge_sobel


@torch.no_grad()
def _dip_steered_phase_disc(cos_ph: torch.Tensor, sin_ph: torch.Tensor, px: torch.Tensor, py: torch.Tensor, hw_t: int = 5, chunk_il: int = 32):
    NI, NX, NT = cos_ph.shape
    device = cos_ph.device
    c_pad = F.pad(cos_ph[None, None], (0, 0, 1, 1, 1, 1), mode="replicate")[0, 0]
    s_pad = F.pad(sin_ph[None, None], (0, 0, 1, 1, 1, 1), mode="replicate")[0, 0]
    t_grid = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :]
    v_len = 2 * hw_t + 1
    offs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)]
    out = torch.empty_like(cos_ph)
    for i0 in range(0, NI, chunk_il):
        i1 = min(i0 + chunk_il, NI)
        ci = i1 - i0
        px_c, py_c = px[i0:i1], py[i0:i1]
        sc = torch.zeros((ci, NX, NT), dtype=torch.float32, device=device)
        ss = torch.zeros((ci, NX, NT), dtype=torch.float32, device=device)
        for di, dj in offs:
            c_src = c_pad[i0 + 1 + di : i1 + 1 + di, 1 + dj : 1 + NX + dj, :]
            s_src = s_pad[i0 + 1 + di : i1 + 1 + di, 1 + dj : 1 + NX + dj, :]
            if di == 0 and dj == 0:
                sc += c_src
                ss += s_src
            else:
                ts = t_grid + di * px_c + dj * py_c
                sc += sample_time_cubic(c_src, ts)
                ss += sample_time_cubic(s_src, ts)
        R = torch.sqrt((sc / 9.0) ** 2 + (ss / 9.0) ** 2 + 1e-8)
        R = F.avg_pool1d(F.pad(R.reshape(-1, 1, NT), (hw_t, hw_t), mode="replicate"), v_len, 1).reshape(ci, NX, NT)
        out[i0:i1] = (1.0 - R).clamp(0.0, 1.0)
    return out


@torch.no_grad()
def _ridge_focus_2d_xy(vol_t: torch.Tensor, sharpness: float = 2.2, floor_ratio: float = 0.18) -> torch.Tensor:
    NI, NX, NT = vol_t.shape
    device = vol_t.device
    k0 = gaussian_kernel_1d(1.2, 0, device)
    k1 = gaussian_kernel_1d(1.2, 1, device)
    kz = gaussian_kernel_1d(1.5, 0, device)
    k_one = torch.ones(1, device=device)
    vs = sep_conv3d(vol_t[None, None], k0, k0, kz)
    gx = sep_conv3d(vs, k1, k0, k_one)
    gy = sep_conv3d(vs, k0, k1, k_one)
    hxx = sep_conv3d(gx, k1, k0, k_one)[0, 0]
    hyy = sep_conv3d(gy, k0, k1, k_one)[0, 0]
    hxy = sep_conv3d(gx, k0, k1, k_one)[0, 0]

    diff = hxx - hyy
    disc = torch.sqrt(diff * diff + 4.0 * hxy * hxy + 1e-12)
    lmin = 0.5 * (hxx + hyy - disc)
    nx_a, ny_a = -hxy, hxx - lmin
    nrm_a = torch.sqrt(nx_a * nx_a + ny_a * ny_a + 1e-12)
    nx_b, ny_b = hyy - lmin, -hxy
    nrm_b = torch.sqrt(nx_b * nx_b + ny_b * ny_b + 1e-12)
    use_a = nrm_a >= nrm_b
    nx = torch.where(use_a, nx_a / nrm_a, nx_b / nrm_b)
    ny = torch.where(use_a, ny_a / nrm_a, ny_b / nrm_b)

    v_flat = vol_t.reshape(-1)
    ix = torch.arange(NI, dtype=torch.float32, device=device)[:, None, None].expand(NI, NX, NT)
    iy = torch.arange(NX, dtype=torch.float32, device=device)[None, :, None].expand(NI, NX, NT)
    iz = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :].expand(NI, NX, NT)

    p1 = bilinear_sample_xy(v_flat, ix + 1.2 * nx, iy + 1.2 * ny, iz, NI, NX, NT)
    m1 = bilinear_sample_xy(v_flat, ix - 1.2 * nx, iy - 1.2 * ny, iz, NI, NX, NT)
    p2 = bilinear_sample_xy(v_flat, ix + 2.2 * nx, iy + 2.2 * ny, iz, NI, NX, NT)
    m2 = bilinear_sample_xy(v_flat, ix - 2.2 * nx, iy - 2.2 * ny, iz, NI, NX, NT)

    nbr_max = torch.maximum(torch.maximum(p1, m1), 0.9 * torch.maximum(p2, m2))
    ratio = (vol_t / (nbr_max + 1e-5)).clamp(0.0, 1.2)
    ridge_w = torch.clamp(ratio ** sharpness, min=floor_ratio, max=1.0)
    is_crest = (vol_t >= p1) & (vol_t >= m1)
    return vol_t * torch.where(is_crest, torch.ones_like(ridge_w), ridge_w)


@torch.no_grad()
def run_tiled_marr_pca(vol_fef: np.ndarray, dt_s: float, device: torch.device) -> np.ndarray:
    t0 = time.time()
    NI, NX, NT = vol_fef.shape
    il_tiles = generate_tile_ranges(NI, core=128, halo=16)
    xl_tiles = generate_tile_ranges(NX, core=128, halo=16)
    all_tiles = [(is0, ie0, tis, tie, js0, je0, tjs, tje) for is0, ie0, tis, tie in il_tiles for js0, je0, tjs, tje in xl_tiles]

    def compute_16_attrs(tile_np):
        vt = torch.from_numpy(tile_np.astype(np.float32)).to(device)
        va = apply_agc(vt, win_samples=101)
        px, py = estimate_3d_dip_gst(va, sigma_g=(1.0, 1.0, 1.0), sigma_s=(2.0, 2.0, 4.0))
        attrs = []
        s1, e1 = _dip_steered_sharp_edges(va, px, py, hw_t=6)
        s2, e2 = _dip_steered_sharp_edges(va, px, py, hw_t=12)
        attrs.extend([s1, e1, s2, e2])
        nyq = 0.5 / dt_s
        peak_freqs = [f for f in (15, 25, 45, 70) if f < 0.85 * nyq]
        mb = _marr_wavelet_decompose(va, peak_freqs, dt_s=dt_s)
        for fm in peak_freqs:
            br, _, cph, sph = mb.pop(fm)
            hw_f = min(14, max(5, int(round(0.45 / (fm * dt_s)))))
            sb, eb = _dip_steered_sharp_edges(br, px, py, hw_t=hw_f)
            pb = _dip_steered_phase_disc(cph, sph, px, py, hw_t=hw_f)
            attrs.extend([sb, eb, pb])
            del br, cph, sph
        del vt, va, px, py, mb
        return attrs

    print(f"  [Marr-PCA] Fitting global multiscale PCA ({len(all_tiles)} tiles)...")
    sample_ids = sorted(list({0, len(all_tiles) // 3, (2 * len(all_tiles)) // 3, len(all_tiles) - 1}))
    sum_x = sum_x2 = None
    n_tot = 0
    chunks = []
    for tid in sample_ids:
        is0, ie0, tis, tie, js0, je0, tjs, tje = all_tiles[tid]
        attrs = compute_16_attrs(vol_fef[tis:tie, tjs:tje, :])
        mat = np.stack([a[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy().ravel()[::8] for a in attrs], axis=1)
        if sum_x is None:
            sum_x = np.zeros(mat.shape[1], dtype=np.float64)
            sum_x2 = np.zeros(mat.shape[1], dtype=np.float64)
        sum_x += mat.sum(axis=0)
        sum_x2 += (mat * mat).sum(axis=0)
        n_tot += mat.shape[0]
        chunks.append(mat)
        del attrs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mu = (sum_x / max(n_tot, 1)).astype(np.float32)
    sd = np.sqrt(np.maximum(sum_x2 / max(n_tot, 1) - mu * mu, 1e-12)).astype(np.float32)
    X_std = np.concatenate([np.clip((m - mu) / sd, -3.0, 6.0) for m in chunks], axis=0)
    cov = (X_std.T @ X_std) / float(max(X_std.shape[0], 1))
    evals, evecs = np.linalg.eigh(cov)
    w_pc1 = evecs[:, np.argmax(evals)].astype(np.float32)
    if np.sum(w_pc1) < 0:
        w_pc1 = -w_pc1
    p05_shift = float(np.percentile(X_std @ w_pc1, 5.0))
    K = len(w_pc1)

    pca_clean = np.empty((NI, NX, NT), dtype=np.float32)
    k_lat = gaussian_kernel_1d(5.0, 0, device)
    k_z1 = gaussian_kernel_1d(1.0, 0, device)
    for is0, ie0, tis, tie, js0, je0, tjs, tje in all_tiles:
        attrs = compute_16_attrs(vol_fef[tis:tie, tjs:tje, :])
        fused = torch.zeros_like(attrs[0])
        for j in range(K):
            fused += float(w_pc1[j]) * ((attrs[j] - float(mu[j])) / float(sd[j])).clamp(-3.0, 6.0)
        fused = (fused - p05_shift).clamp(min=0.0)
        lat_bg = sep_conv3d(fused[None, None], k_lat, k_lat, k_z1)[0, 0]
        p_cl = (fused - 0.45 * lat_bg).clamp(min=0.0)
        pca_clean[is0:ie0, js0:je0, :] = p_cl[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy()
        del attrs, fused, lat_bg, p_cl
        if device.type == "cuda":
            torch.cuda.empty_cache()

    m_i = min(16, NI // 4)
    m_x = min(16, NX // 4)
    sl_c = (slice(m_i, NI - m_i), slice(m_x, NX - m_x), slice(None))
    t_rms = np.sqrt(np.mean(pca_clean[sl_c] ** 2, axis=(0, 1)) + 1e-6)
    k_tr = gaussian_kernel_1d(min(35.0, NT / 4.0), 0, torch.device("cpu")).numpy()
    t_rms_s = np.convolve(np.pad(t_rms, len(k_tr) // 2, mode="edge"), k_tr, mode="valid")[:NT]
    scale_t = np.clip(t_rms_s / float(np.mean(t_rms_s) + 1e-8), 0.5, 2.0).astype(np.float32)
    pca_clean /= scale_t[None, None, :]
    p995 = float(np.quantile(pca_clean[sl_c][::2, ::2, ::2].ravel(), 0.995)) + 1e-6
    pca_clean = np.clip(pca_clean / p995, 0.0, 1.5)

    attr_sharp = np.empty_like(pca_clean)
    for is0, ie0, tis, tie, js0, je0, tjs, tje in all_tiles:
        pt = torch.from_numpy(pca_clean[tis:tie, tjs:tje, :]).to(device).clamp(min=0.0).pow(0.80)
        rs = _ridge_focus_2d_xy(pt, sharpness=2.2, floor_ratio=0.18)
        attr_sharp[is0:ie0, js0:je0, :] = rs[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy()
        del pt, rs
        if device.type == "cuda":
            torch.cuda.empty_cache()
    q995_s = float(np.quantile(attr_sharp[sl_c][::2, ::2, ::2].ravel(), 0.995)) + 1e-6
    attr_sharp = np.clip(attr_sharp / q995_s, 0.0, 1.5).astype(np.float32)
    print(f"  [Marr-PCA] Done in {time.time() - t0:.1f} s.")
    return attr_sharp


# ==============================================================================
# 4. Upgrade v2: Sharp Hard-Voting 3D Optimal Surface Voting (3D OSV)
# ==============================================================================
@torch.no_grad()
def _oriented_3d_fault_plane_scan(attr_t: torch.Tensor, half_len_strike: int = 3, half_len_z: int = 10, normal_offset: float = 2.2, normal_contrast_alpha: float = 0.78):
    NI, NX, NT = attr_t.shape
    device = attr_t.device
    a = attr_t.clamp(min=0.0)
    strikes_deg = np.arange(0, 180, 10)
    dip_slopes = [-0.40, -0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40]

    def shift_xy_vol(vol: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
        if abs(dx) < 1e-5 and abs(dy) < 1e-5:
            return vol
        x0, y0 = int(np.floor(dx)), int(np.floor(dy))
        wx, wy = float(dx - x0), float(dy - y0)

        def get_int(sx: int, sy: int):
            ix_s = torch.arange(NI, device=device).add(sx).clamp(0, NI - 1)
            iy_s = torch.arange(NX, device=device).add(sy).clamp(0, NX - 1)
            return vol[ix_s][:, iy_s]

        v00 = get_int(x0, y0)
        if wx == 0.0 and wy == 0.0:
            return v00
        elif wx == 0.0:
            return (1.0 - wy) * v00 + wy * get_int(x0, y0 + 1)
        elif wy == 0.0:
            return (1.0 - wx) * v00 + wx * get_int(x0 + 1, y0)
        v10, v01, v11 = get_int(x0 + 1, y0), get_int(x0, y0 + 1), get_int(x0 + 1, y0 + 1)
        return (1.0 - wx) * ((1.0 - wy) * v00 + wy * v01) + wx * ((1.0 - wy) * v10 + wy * v11)

    best_fl = torch.zeros_like(a)
    best_phi = torch.zeros_like(a)
    best_slope = torch.zeros_like(a)
    s_steps = list(range(-half_len_strike, half_len_strike + 1))
    z_steps = list(range(-half_len_z, half_len_z + 1, 2))
    w_s = np.exp(-0.5 * (np.array(s_steps, dtype=np.float32) / max(half_len_strike * 0.75, 1.0)) ** 2); w_s /= w_s.sum()
    w_z = np.exp(-0.5 * (np.array(z_steps, dtype=np.float32) / max(half_len_z * 0.70, 1.0)) ** 2); w_z /= w_z.sum()
    pad_z = half_len_z + 1

    for phi_deg in strikes_deg:
        phi = float(np.deg2rad(phi_deg))
        sx_u, sy_u = float(np.cos(phi)), float(np.sin(phi))
        nx_u, ny_u = -sy_u, sx_u
        a_strike = torch.zeros_like(a)
        for ds, ws in zip(s_steps, w_s):
            a_strike += float(ws) * shift_xy_vol(a, ds * sx_u, ds * sy_u)
        as_pad = F.pad(a_strike[None, None], (pad_z, pad_z, 0, 0, 0, 0), mode="replicate")[0, 0]
        for slope in dip_slopes:
            on_plane = torch.zeros_like(a)
            for dz, wz in zip(z_steps, w_z):
                on_plane += float(wz) * shift_xy_vol(as_pad[:, :, pad_z + dz : pad_z + dz + NT], dz * slope * nx_u, dz * slope * ny_u)
            off_p = shift_xy_vol(on_plane, normal_offset * nx_u, normal_offset * ny_u)
            off_m = shift_xy_vol(on_plane, -normal_offset * nx_u, -normal_offset * ny_u)
            shoulder = 0.5 * (off_p + off_m)
            contrast = (1.0 - normal_contrast_alpha * (shoulder / (on_plane + 1e-4))).clamp(0.0, 1.0)
            score = on_plane * (0.25 + 0.75 * contrast)
            better = score > best_fl
            best_fl = torch.where(better, score, best_fl)
            best_phi = torch.where(better, torch.full_like(best_phi, phi), best_phi)
            best_slope = torch.where(better, torch.full_like(best_slope, float(slope)), best_slope)
    return best_fl, best_phi, best_slope


@torch.no_grad()
def _thin_3d_fault_normal(fl: torch.Tensor, phi: torch.Tensor, strict: bool = False) -> torch.Tensor:
    NI, NX, NT = fl.shape
    device = fl.device
    fl_flat = fl.reshape(-1)
    nx, ny = -torch.sin(phi), torch.cos(phi)
    ix = torch.arange(NI, dtype=torch.float32, device=device)[:, None, None].expand(NI, NX, NT)
    iy = torch.arange(NX, dtype=torch.float32, device=device)[None, :, None].expand(NI, NX, NT)
    iz = torch.arange(NT, dtype=torch.float32, device=device)[None, None, :].expand(NI, NX, NT)
    p1 = bilinear_sample_xy(fl_flat, ix + nx, iy + ny, iz, NI, NX, NT)
    m1 = bilinear_sample_xy(fl_flat, ix - nx, iy - ny, iz, NI, NX, NT)
    is_max = (fl >= p1) & (fl >= m1)
    if strict:
        return torch.where(is_max, fl, torch.zeros_like(fl))
    p2 = bilinear_sample_xy(fl_flat, ix + 2.0 * nx, iy + 2.0 * ny, iz, NI, NX, NT)
    m2 = bilinear_sample_xy(fl_flat, ix - 2.0 * nx, iy - 2.0 * ny, iz, NI, NX, NT)
    nbr_m = torch.maximum(torch.maximum(p1, m1), 0.9 * torch.maximum(p2, m2))
    soft_w = torch.clamp((fl / (nbr_m + 1e-5)) ** 2.5, 0.0, 1.0)
    return torch.where(is_max, fl, fl * soft_w * 0.45)


@torch.no_grad()
def _hard_vote_osv_3d(fl, fl_thin, phi, slope, seed_thr=0.24, seed_stride=(1, 1, 2), ru=7, rv=16, w_max=3, w_step=0.75, smooth_pen=0.08, surface_trim_thr=0.14, batch_seeds=4096):
    NI, NX, NT = fl.shape
    device = fl.device
    N_vox = NI * NX * NT
    fl_flat = fl.reshape(-1)
    si, sj, st = seed_stride
    gi = torch.arange(2, max(3, NI - 2), si, device=device)
    gj = torch.arange(2, max(3, NX - 2), sj, device=device)
    gt = torch.arange(2, max(3, NT - 2), st, device=device)
    Is, Js, Ts = torch.meshgrid(gi, gj, gt, indexing="ij")
    Is, Js, Ts = Is.reshape(-1), Js.reshape(-1), Ts.reshape(-1)
    keep_s = (fl_thin[Is, Js, Ts] > 0) & (fl[Is, Js, Ts] >= seed_thr)
    Is, Js, Ts = Is[keep_s], Js[keep_s], Ts[keep_s]
    M = Is.numel()

    vote_acc = torch.zeros(N_vox, dtype=torch.float32, device=device)
    vote_c2p = torch.zeros(N_vox, dtype=torch.float32, device=device)
    vote_s2p = torch.zeros(N_vox, dtype=torch.float32, device=device)
    if M == 0:
        return vote_acc.reshape(NI, NX, NT), vote_c2p.reshape(NI, NX, NT), vote_s2p.reshape(NI, NX, NT)

    u_vec = torch.arange(-ru, ru + 1, dtype=torch.float32, device=device)
    v_vec = torch.arange(-rv, rv + 1, 1, dtype=torch.float32, device=device)
    n_w_half = int(round(w_max / w_step))
    w_vec = torch.arange(-n_w_half, n_w_half + 1, dtype=torch.float32, device=device) * w_step
    Nu, Nv, Nw = u_vec.numel(), v_vec.numel(), w_vec.numel()
    u0_idx, v0_idx, w0_idx = ru, rv, n_w_half
    patch_taper = (torch.exp(-0.5 * (u_vec / (ru * 0.85)) ** 2)[:, None] *
                   torch.exp(-0.5 * (v_vec / (rv * 0.85)) ** 2)[None, :])[None, :, :]
    w_idx_grid = torch.arange(Nw, dtype=torch.float32, device=device)[None, None, :]
    k_ar = torch.arange(Nw, device=device)[None, :]

    def viterbi_1d_pinned(scores: torch.Tensor, center_idx: int, pen: float) -> torch.Tensor:
        B, L, K = scores.shape
        w_opt = torch.empty((B, L), dtype=torch.long, device=device)
        w_opt[:, center_idx] = w0_idx
        dp = torch.full((B, K), -1e6, dtype=torch.float32, device=device)
        dp[:, w0_idx] = scores[:, center_idx, w0_idx]
        ptr = torch.empty((B, L - center_idx, K), dtype=torch.long, device=device)
        for t in range(center_idx + 1, L):
            left = F.pad(dp[:, :-1], (1, 0), value=-1e6) - pen
            right = F.pad(dp[:, 1:], (0, 1), value=-1e6) - pen
            bv, br = torch.stack([left, dp, right], dim=-1).max(dim=-1)
            dp = scores[:, t, :] + bv
            ptr[:, t - center_idx, :] = (k_ar + br - 1).clamp(0, K - 1)
        ck = dp.argmax(dim=-1)
        w_opt[:, L - 1] = ck
        for t in range(L - 1, center_idx, -1):
            ck = ptr[:, t - center_idx, :].gather(1, ck[:, None]).squeeze(1)
            w_opt[:, t - 1] = ck
        w_opt[:, center_idx] = w0_idx

        dp = torch.full((B, K), -1e6, dtype=torch.float32, device=device)
        dp[:, w0_idx] = scores[:, center_idx, w0_idx]
        ptr = torch.empty((B, center_idx + 1, K), dtype=torch.long, device=device)
        for t in range(center_idx - 1, -1, -1):
            left = F.pad(dp[:, :-1], (1, 0), value=-1e6) - pen
            right = F.pad(dp[:, 1:], (0, 1), value=-1e6) - pen
            bv, br = torch.stack([left, dp, right], dim=-1).max(dim=-1)
            dp = scores[:, t, :] + bv
            ptr[:, t, :] = (k_ar + br - 1).clamp(0, K - 1)
        ck = dp.argmax(dim=-1)
        w_opt[:, 0] = ck
        for t in range(0, center_idx):
            ck = ptr[:, t, :].gather(1, ck[:, None]).squeeze(1)
            w_opt[:, t + 1] = ck
        w_opt[:, center_idx] = w0_idx
        return w_opt

    for b0 in range(0, M, batch_seeds):
        b1 = min(b0 + batch_seeds, M)
        xs, ys, zs = Is[b0:b1].float(), Js[b0:b1].float(), Ts[b0:b1].float()
        ph = phi[Is[b0:b1], Js[b0:b1], Ts[b0:b1]]
        sl = slope[Is[b0:b1], Js[b0:b1], Ts[b0:b1]]
        seed_val = fl[Is[b0:b1], Js[b0:b1], Ts[b0:b1]]
        B = xs.numel()
        sx, sy = torch.cos(ph), torch.sin(ph)
        nx, ny = -sy, sx
        vw_s = v_vec[None, None, :, None] * sl[:, None, None, None] + w_vec[None, None, None, :]
        px = xs[:, None, None, None] + u_vec[None, :, None, None] * sx[:, None, None, None] + vw_s * nx[:, None, None, None]
        py = ys[:, None, None, None] + u_vec[None, :, None, None] * sy[:, None, None, None] + vw_s * ny[:, None, None, None]
        pz = (zs[:, None, None, None] + v_vec[None, None, :, None]).expand(B, Nu, Nv, Nw)
        inb = (px >= 1.0) & (px < NI - 2.0) & (py >= 1.0) & (py < NX - 2.0) & (pz >= 1.0) & (pz < NT - 2.0)
        L_loc = torch.where(inb, bilinear_sample_xy(fl_flat, px, py, pz, NI, NX, NT), torch.zeros_like(px))

        w_pin = viterbi_1d_pinned(L_loc.mean(dim=2), u0_idx, pen=smooth_pen * 1.2).reshape(B * Nu)
        BN = B * Nu
        L_guided = L_loc.reshape(BN, Nv, Nw) - 0.025 * ((w_idx_grid - w_pin[:, None, None].float()) ** 2)
        w_surf = torch.empty((BN, Nv), dtype=torch.long, device=device)
        w_surf[:, v0_idx] = w_pin
        row_idx = torch.arange(BN, device=device)

        dp = torch.full((BN, Nw), -1e6, dtype=torch.float32, device=device)
        dp[row_idx, w_pin] = L_guided[row_idx, v0_idx, w_pin]
        ptr = torch.empty((BN, Nv - v0_idx, Nw), dtype=torch.long, device=device)
        for v in range(v0_idx + 1, Nv):
            left = F.pad(dp[:, :-1], (1, 0), value=-1e6) - smooth_pen
            right = F.pad(dp[:, 1:], (0, 1), value=-1e6) - smooth_pen
            bv, br = torch.stack([left, dp, right], dim=-1).max(dim=-1)
            dp = L_guided[:, v, :] + bv
            ptr[:, v - v0_idx, :] = (k_ar + br - 1).clamp(0, Nw - 1)
        ck = dp.argmax(dim=-1)
        w_surf[:, Nv - 1] = ck
        for v in range(Nv - 1, v0_idx, -1):
            ck = ptr[:, v - v0_idx, :].gather(1, ck[:, None]).squeeze(1)
            w_surf[:, v - 1] = ck
        w_surf[:, v0_idx] = w_pin

        dp = torch.full((BN, Nw), -1e6, dtype=torch.float32, device=device)
        dp[row_idx, w_pin] = L_guided[row_idx, v0_idx, w_pin]
        ptr = torch.empty((BN, v0_idx + 1, Nw), dtype=torch.long, device=device)
        for v in range(v0_idx - 1, -1, -1):
            left = F.pad(dp[:, :-1], (1, 0), value=-1e6) - smooth_pen
            right = F.pad(dp[:, 1:], (0, 1), value=-1e6) - smooth_pen
            bv, br = torch.stack([left, dp, right], dim=-1).max(dim=-1)
            dp = L_guided[:, v, :] + bv
            ptr[:, v, :] = (k_ar + br - 1).clamp(0, Nw - 1)
        ck = dp.argmax(dim=-1)
        w_surf[:, 0] = ck
        for v in range(0, v0_idx):
            ck = ptr[:, v, :].gather(1, ck[:, None]).squeeze(1)
            w_surf[:, v + 1] = ck
        w_surf[:, v0_idx] = w_pin

        w_surf_3d = w_surf.reshape(B, Nu, Nv, 1)
        surf_val = L_loc.gather(3, w_surf_3d).squeeze(-1)
        surf_x = px.gather(3, w_surf_3d).squeeze(-1)
        surf_y = py.gather(3, w_surf_3d).squeeze(-1)
        surf_z = pz.gather(3, w_surf_3d).squeeze(-1)
        surf_inb = inb.gather(3, w_surf_3d).squeeze(-1)

        surf_mean = surf_val.mean(dim=(1, 2), keepdim=True)
        sv_smooth = F.avg_pool2d(F.pad(surf_val[:, None], (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)[:, 0]
        keep_v = surf_inb & (sv_smooth >= surface_trim_thr) & (surf_mean >= surface_trim_thr * 1.15)
        if keep_v.any():
            w_vote = seed_val[:, None, None] * surf_mean * (0.4 + 0.6 * sv_smooth) * patch_taper
            xi = surf_x[keep_v].round().long().clamp(0, NI - 1)
            yi = surf_y[keep_v].round().long().clamp(0, NX - 1)
            zi = surf_z[keep_v].round().long().clamp(0, NT - 1)
            fidx = (xi * NX + yi) * NT + zi
            wv = w_vote[keep_v]
            vote_acc.scatter_add_(0, fidx, wv)
            vote_c2p.scatter_add_(0, fidx, wv * torch.cos(2.0 * ph)[:, None, None].expand(B, Nu, Nv)[keep_v])
            vote_s2p.scatter_add_(0, fidx, wv * torch.sin(2.0 * ph)[:, None, None].expand(B, Nu, Nv)[keep_v])

    return vote_acc.reshape(NI, NX, NT), vote_c2p.reshape(NI, NX, NT), vote_s2p.reshape(NI, NX, NT)


@torch.no_grad()
def run_tiled_sharp_osv_3d(attr_sharp_pad: np.ndarray, halo_i0: int, halo_i1: int, halo_x0: int, halo_x1: int, device: torch.device) -> np.ndarray:
    t0 = time.time()
    NI, NX, NT = attr_sharp_pad.shape
    core, thalo, blend = 160, 20, 10
    il_tiles = generate_tile_ranges(NI, core=core, halo=thalo)
    xl_tiles = generate_tile_ranges(NX, core=core, halo=thalo)
    tot = len(il_tiles) * len(xl_tiles)
    print(f"  [3D OSV] 162-orientation scan + hard voting ({tot} tiles)...")

    fl_full = np.empty((NI, NX, NT), dtype=np.float16)
    phi_full = np.empty((NI, NX, NT), dtype=np.float16)
    slp_full = np.empty((NI, NX, NT), dtype=np.float16)

    for is0, ie0, tis, tie in il_tiles:
        for js0, je0, tjs, tje in xl_tiles:
            at = torch.from_numpy(attr_sharp_pad[tis:tie, tjs:tje, :]).to(device)
            fl_t, phi_t, slp_t = _oriented_3d_fault_plane_scan(at)
            fl_full[is0:ie0, js0:je0, :] = fl_t[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy().astype(np.float16)
            phi_full[is0:ie0, js0:je0, :] = phi_t[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy().astype(np.float16)
            slp_full[is0:ie0, js0:je0, :] = slp_t[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy().astype(np.float16)
            del at, fl_t, phi_t, slp_t
            if device.type == "cuda":
                torch.cuda.empty_cache()

    sub_sl = fl_full[halo_i0 : NI - halo_i1 : 2, halo_x0 : NX - halo_x1 : 2, ::2].astype(np.float32)
    fl_q99 = float(np.quantile(sub_sl, 0.995)) + 1e-6
    seed_thr = float(np.quantile(np.clip(sub_sl / fl_q99, 0.0, 1.5), 0.86))

    acc_v = np.zeros((NI, NX, NT), dtype=np.float32)
    acc_c2p = np.zeros((NI, NX, NT), dtype=np.float32)
    acc_s2p = np.zeros((NI, NX, NT), dtype=np.float32)
    acc_w = np.zeros((NI, NX, 1), dtype=np.float32)

    for is0, ie0, tis, tie in il_tiles:
        for js0, je0, tjs, tje in xl_tiles:
            fl_t = (torch.from_numpy(fl_full[tis:tie, tjs:tje, :].astype(np.float32)).to(device) / fl_q99).clamp(0.0, 1.5)
            phi_t = torch.from_numpy(phi_full[tis:tie, tjs:tje, :].astype(np.float32)).to(device)
            slp_t = torch.from_numpy(slp_full[tis:tie, tjs:tje, :].astype(np.float32)).to(device)
            fl_st = _thin_3d_fault_normal(fl_t, phi_t, strict=True)
            va, vc, vs = _hard_vote_osv_3d(fl_t, fl_st, phi_t, slp_t, seed_thr=seed_thr)
            bi0, bi1 = max(tis, is0 - (blend if is0 > 0 else 0)), min(tie, ie0 + (blend if ie0 < NI else 0))
            bj0, bj1 = max(tjs, js0 - (blend if js0 > 0 else 0)), min(tje, je0 + (blend if je0 < NX else 0))
            wi = make_1d_taper(bi1 - bi0, min((is0 - bi0) * 2 if is0 > 0 else 0, bi1 - bi0), min((bi1 - ie0) * 2 if ie0 < NI else 0, bi1 - bi0))
            wj = make_1d_taper(bj1 - bj0, min((js0 - bj0) * 2 if js0 > 0 else 0, bj1 - bj0), min((bj1 - je0) * 2 if je0 < NX else 0, bj1 - bj0))
            w2d = (wi[:, None] * wj[None, :])[:, :, None]
            acc_v[bi0:bi1, bj0:bj1, :] += va[bi0 - tis : bi1 - tis, bj0 - tjs : bj1 - tjs, :].cpu().numpy() * w2d
            acc_c2p[bi0:bi1, bj0:bj1, :] += vc[bi0 - tis : bi1 - tis, bj0 - tjs : bj1 - tjs, :].cpu().numpy() * w2d
            acc_s2p[bi0:bi1, bj0:bj1, :] += vs[bi0 - tis : bi1 - tis, bj0 - tjs : bj1 - tjs, :].cpu().numpy() * w2d
            acc_w[bi0:bi1, bj0:bj1, :] += w2d
            del fl_t, phi_t, slp_t, fl_st, va, vc, vs
            if device.type == "cuda":
                torch.cuda.empty_cache()

    del fl_full, slp_full
    acc_w = np.maximum(acc_w, 1e-6)
    acc_v /= acc_w
    acc_c2p /= acc_w
    acc_s2p /= acc_w
    phi_voted = np.where(acc_v > 1e-6, (0.5 * np.arctan2(acc_s2p, acc_c2p)) % np.pi, phi_full.astype(np.float32)).astype(np.float16)
    del acc_c2p, acc_s2p, acc_w, phi_full

    sub_v = acc_v[halo_i0 : NI - halo_i1 : 2, halo_x0 : NX - halo_x1 : 2, ::2]
    nz = sub_v[sub_v > 0]
    med_g = float(np.quantile(nz, 0.50)) if nz.size > 0 else 1.0
    v_log = np.log1p(acc_v / max(med_g, 1e-6)).astype(np.float32)
    del acc_v

    c_ni = NI - halo_i0 - halo_i1
    c_nx = NX - halo_x0 - halo_x1
    osv_int = np.empty((c_ni, c_nx, NT), dtype=np.float32)
    for is0, ie0, tis, tie in generate_tile_ranges(c_ni, core=160, halo=12):
        for js0, je0, tjs, tje in generate_tile_ranges(c_nx, core=160, halo=12):
            vt = torch.from_numpy(v_log[halo_i0 + tis : halo_i0 + tie, halo_x0 + tjs : halo_x0 + tje, :]).to(device)
            pt = torch.from_numpy(phi_voted[halo_i0 + tis : halo_i0 + tie, halo_x0 + tjs : halo_x0 + tje, :].astype(np.float32)).to(device)
            vth = _thin_3d_fault_normal(vt, pt, strict=False)
            osv_int[is0:ie0, js0:je0, :] = vth[is0 - tis : ie0 - tis, js0 - tjs : je0 - tjs, :].cpu().numpy()
            del vt, pt, vth
            if device.type == "cuda":
                torch.cuda.empty_cache()

    q995 = float(np.quantile(osv_int[::2, ::2, ::2], 0.995)) + 1e-6
    osv_01 = np.clip(osv_int / q995, 0.0, 1.0).astype(np.float16)
    print(f"  [3D OSV] Done in {time.time() - t0:.1f} s.")
    return osv_01


# ==============================================================================
# 5. Upgrade v5: GPU Multi-Scale 3D Volumetric Structural Curvature (Curv-MS)
# ==============================================================================
@torch.no_grad()
def run_tiled_multiscale_curvature_3d(vol_raw_pad: np.ndarray, halo_i0: int, halo_i1: int, halo_x0: int, halo_x1: int, device: torch.device) -> np.ndarray:
    t0 = time.time()
    NI, NX, NT = vol_raw_pad.shape
    c_ni = NI - halo_i0 - halo_i1
    c_nx = NX - halo_x0 - halo_x1
    out_s = np.empty((c_ni, c_nx, NT), dtype=np.float32)
    out_l = np.empty((c_ni, c_nx, NT), dtype=np.float32)

    k0_s, k1_s, k0_zs = gaussian_kernel_1d(2.0, 0, device), gaussian_kernel_1d(2.0, 1, device), gaussian_kernel_1d(3.0, 0, device)
    k0_l, k1_l, k0_zl = gaussian_kernel_1d(4.5, 0, device), gaussian_kernel_1d(4.5, 1, device), gaussian_kernel_1d(5.0, 0, device)

    def curv_scale(p_t, q_t, k0, k1, kz):
        p4, q4 = p_t[None, None], q_t[None, None]
        a = 0.5 * sep_conv3d(p4, k1, k0, kz)[0, 0]
        b = 0.5 * sep_conv3d(q4, k0, k1, kz)[0, 0]
        c = 0.5 * (sep_conv3d(p4, k0, k1, kz)[0, 0] + sep_conv3d(q4, k1, k0, kz)[0, 0])
        rad = torch.sqrt((a - b) * (a - b) + c * c + 1e-12)
        kp, kn = (a + b) + rad, (a + b) - rad
        return torch.sqrt(0.5 * (kp * kp + kn * kn) + 1e-12)

    il_tiles = generate_tile_ranges(c_ni, core=160, halo=20)
    xl_tiles = generate_tile_ranges(c_nx, core=160, halo=20)
    print(f"  [Curv-MS] Running 3D multi-scale structural curvature ({len(il_tiles)*len(xl_tiles)} tiles)...")
    for is0, ie0, tis, tie in il_tiles:
        for js0, je0, tjs, tje in xl_tiles:
            pi0 = max(0, halo_i0 + tis)
            pi1 = min(NI, halo_i0 + tie)
            pj0 = max(0, halo_x0 + tjs)
            pj1 = min(NX, halo_x0 + tje)
            vt = torch.from_numpy(vol_raw_pad[pi0:pi1, pj0:pj1, :].astype(np.float32)).to(device)
            px, py = estimate_3d_dip_gst(vt, sigma_g=(1.0, 1.0, 1.0), sigma_s=(2.5, 2.5, 5.0))
            px, py = px.clamp(-1.2, 1.2), py.clamp(-1.2, 1.2)
            del vt
            cs = curv_scale(px, py, k0_s, k1_s, k0_zs)
            cl = curv_scale(px, py, k0_l, k1_l, k0_zl)
            ci0, ci1 = (halo_i0 + is0) - pi0, (halo_i0 + ie0) - pi0
            cj0, cj1 = (halo_x0 + js0) - pj0, (halo_x0 + je0) - pj0
            out_s[is0:ie0, js0:je0, :] = cs[ci0:ci1, cj0:cj1, :].cpu().numpy()
            out_l[is0:ie0, js0:je0, :] = cl[ci0:ci1, cj0:cj1, :].cpu().numpy()
            del px, py, cs, cl
            if device.type == "cuda":
                torch.cuda.empty_cache()

    def robust01(arr):
        sub = arr[::2, ::2, ::2]
        q50 = float(np.percentile(sub, 50.0))
        q99 = float(np.percentile(sub, 99.0)) + 1e-8
        return np.clip((arr - q50) / max(q99 - q50, 1e-8), 0.0, 1.0)

    c_ms = (0.60 * robust01(out_s) + 0.40 * robust01(out_l)).astype(np.float16)
    print(f"  [Curv-MS] Done in {time.time() - t0:.1f} s.")
    return c_ms
