import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock3D(nn.Module):
    def __init__(self, ch: int, reduction: int = 4):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc1 = nn.Conv3d(ch, mid, 1)
        self.fc2 = nn.Conv3d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool3d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.se = SEBlock3D(out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        h = self.se(h)
        return F.silu(h + self.skip(x))


class AttentionGate3D(nn.Module):
    def __init__(self, g_ch: int, x_ch: int, int_ch: int):
        super().__init__()
        self.wg = nn.Conv3d(g_ch, int_ch, 1, bias=False)
        self.wx = nn.Conv3d(x_ch, int_ch, 1, bias=False)
        self.psi = nn.Conv3d(int_ch, 1, 1, bias=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        att = torch.sigmoid(self.psi(F.silu(self.wg(g) + self.wx(x))))
        return x * att


class FaultResUNet3D(nn.Module):
    """4-Stage 3D Attention-ResUNet (4.73M params) for high-resolution 3D fault/fracture segmentation."""
    def __init__(self, base: int = 16):
        super().__init__()
        c1, c2, c3, c4, cb = base, base * 2, base * 4, base * 8, base * 12

        self.enc1 = ResBlock3D(1, c1)
        self.enc2 = ResBlock3D(c1, c2)
        self.enc3 = ResBlock3D(c2, c3)
        self.enc4 = ResBlock3D(c3, c4)
        self.bot = ResBlock3D(c4, cb)

        self.pool = nn.MaxPool3d(2)

        self.up4 = nn.ConvTranspose3d(cb, c4, 2, stride=2)
        self.ag4 = AttentionGate3D(c4, c4, c4 // 2)
        self.dec4 = ResBlock3D(c4 * 2, c4)

        self.up3 = nn.ConvTranspose3d(c4, c3, 2, stride=2)
        self.ag3 = AttentionGate3D(c3, c3, c3 // 2)
        self.dec3 = ResBlock3D(c3 * 2, c3)

        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.ag2 = AttentionGate3D(c2, c2, c2 // 2)
        self.dec2 = ResBlock3D(c2 * 2, c2)

        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.ag1 = AttentionGate3D(c1, c1, c1 // 2)
        self.dec1 = ResBlock3D(c1 * 2, c1)

        self.head = nn.Conv3d(c1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bot(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, self.ag4(d4, e4)], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, self.ag3(d3, e3)], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.ag2(d2, e2)], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.ag1(d1, e1)], dim=1))
        return self.head(d1)


@torch.no_grad()
def apply_agc(vol_t: torch.Tensor, win_samples: int = 101) -> torch.Tensor:
    """Vertical sliding-window RMS AGC."""
    NI, NX, NT = vol_t.shape
    hw = min(win_samples // 2, max(NT // 2 - 1, 1))
    sq = (vol_t * vol_t).reshape(-1, 1, NT)
    rms = torch.sqrt(
        F.avg_pool1d(F.pad(sq, (hw, hw), mode="replicate"), kernel_size=2 * hw + 1, stride=1)
        + 1e-4 * float(vol_t.var().item())
    ).reshape(NI, NX, NT)
    return vol_t / rms


@torch.no_grad()
def preprocess_seismic_for_dl(vol_np: np.ndarray, device: torch.device) -> np.ndarray:
    """Exact inference preprocessing matching synthetic training: vertical AGC(101) + Z-score."""
    NI, NX, NT = vol_np.shape
    out = np.empty((NI, NX, NT), dtype=np.float32)
    chunk = 64
    for i0 in range(0, NI, chunk):
        i1 = min(i0 + chunk, NI)
        vt = torch.from_numpy(vol_np[i0:i1].astype(np.float32)).to(device)
        out[i0:i1] = apply_agc(vt, win_samples=101).cpu().numpy()
    live = np.std(vol_np, axis=-1) > 1e-6
    if live.any():
        mu = float(np.mean(out[live]))
        sd = float(np.std(out[live])) + 1e-6
    else:
        mu, sd = float(np.mean(out)), float(np.std(out)) + 1e-6
    out = np.clip((out - mu) / sd, -5.0, 5.0)
    out[~live] = 0.0
    return out


@torch.no_grad()
def predict_3d_sliding_tta(
    model: nn.Module,
    vol_norm: np.ndarray,
    device: torch.device,
    patch: int = 128,
    stride: int = 64,
    use_tta: bool = True,
) -> np.ndarray:
    """Seamless 3D overlapping sliding-window inference with 3D Hann blending & optional 4x TTA."""
    model.eval()
    NI, NX, NT = vol_norm.shape
    p_i = max(0, patch - NI)
    p_x = max(0, patch - NX)
    p_t = max(0, patch - NT)
    if p_i > 0 or p_x > 0 or p_t > 0:
        v_work = np.pad(vol_norm, ((0, p_i), (0, p_x), (0, p_t)), mode="reflect")
    else:
        v_work = vol_norm
    WI, WX, WT = v_work.shape

    def make_starts(L: int, P: int, S: int):
        if L <= P:
            return [0]
        sts = list(range(0, L - P + 1, S))
        if sts[-1] != L - P:
            sts.append(L - P)
        return sts

    si_list = make_starts(WI, patch, stride)
    sx_list = make_starts(WX, patch, stride)
    st_list = make_starts(WT, patch, stride)

    h1 = 0.05 + 0.95 * np.hanning(patch).astype(np.float32)
    w3d = h1[:, None, None] * h1[None, :, None] * h1[None, None, :]

    acc = np.zeros((WI, WX, WT), dtype=np.float32)
    wsum = np.zeros((WI, WX, WT), dtype=np.float32)

    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for i0 in si_list:
        for x0 in sx_list:
            for t0 in st_list:
                sub = v_work[i0 : i0 + patch, x0 : x0 + patch, t0 : t0 + patch]
                xt = torch.from_numpy(sub[None, None]).to(device)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        p = torch.sigmoid(model(xt))
                        if use_tta:
                            p = p + torch.flip(torch.sigmoid(model(torch.flip(xt, [2]))), [2])
                            p = p + torch.flip(torch.sigmoid(model(torch.flip(xt, [3]))), [3])
                            p = p + torch.flip(torch.sigmoid(model(torch.flip(xt, [2, 3]))), [2, 3])
                            p = p * 0.25
                else:
                    p = torch.sigmoid(model(xt))
                    if use_tta:
                        p = p + torch.flip(torch.sigmoid(model(torch.flip(xt, [2]))), [2])
                        p = p + torch.flip(torch.sigmoid(model(torch.flip(xt, [3]))), [3])
                        p = p + torch.flip(torch.sigmoid(model(torch.flip(xt, [2, 3]))), [2, 3])
                        p = p * 0.25

                p_np = p[0, 0].float().cpu().numpy()
                acc[i0 : i0 + patch, x0 : x0 + patch, t0 : t0 + patch] += p_np * w3d
                wsum[i0 : i0 + patch, x0 : x0 + patch, t0 : t0 + patch] += w3d

    prob = acc / np.maximum(wsum, 1e-6)
    return prob[:NI, :NX, :NT].astype(np.float32)


def load_fault_model(ckpt_path: str, device: torch.device) -> FaultResUNet3D:
    model = FaultResUNet3D(base=16).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model
