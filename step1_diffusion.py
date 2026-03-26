"""
step1_diffusion.py
==================
Step 1 — Train a semi-supervised 1D diffusion UNet on mixed Pool L / Pool U
data and generate synthetic labeled samples for downstream augmentation.

Context from Step 0 (pre-computed, not recomputed here):
    W = 80 samples per window
    4 channels: ch610, ch705, ch810, ch940
    Pool L : 50  windows  (clean, labeled)
    Pool U : 177 windows  (messy, unlabeled)
    t_meeting = 425   (asymmetric MMD minimum)
    T = 1000          (total diffusion timesteps)
    T_L_MAX = 425     (max noise level for Pool L during training)
    T_U_MAX = 575     (max noise level for Pool U during training = T - t_meeting)
"""

# ── Auto-install requirements ─────────────────────────────────────────────────
import subprocess, sys

def _ensure(pkg, import_name=None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        print(f"{pkg} not found — installing …")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

_ensure("openpyxl")
_ensure("torch")
_ensure("scikit-learn", "sklearn")

import os
import math
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS  (all hyperparameters in one place)
# ─────────────────────────────────────────────────────────────────────────────
W            = 80
N_CH         = 4
T            = 1000
T_L_MAX      = 425
T_U_MAX      = 575
S_COSINE     = 0.008

BATCH_SIZE    = 16
N_EPOCHS      = 1000
LR            = 1e-4
CFG_DROPOUT   = 0.15
LABELED_FRAC  = 0.4

DDIM_STEPS    = 50
GUIDANCE_W    = 1.5
GUIDANCE_W_D  = 2.0    # Condition D ablation

PRESERVE_THRESH_SOFT = 0.5
PRESERVE_THRESH_HARD = 0.3

POOL_L_DIR   = "pool_L"
POOL_U_DIR   = "pool_U"
LABELS_CSV   = "labels.csv"
OUTPUT_DIR   = "outputs"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

MAX_W = 98
MIN_W = 60

# Channel maps (identical to step0)
CSV_CHANNEL_MAP = {"ch9": "ch610", "ch12": "ch705",
                   "ch15": "ch810", "ch18": "ch940"}
WL_COLUMN_MAP   = {"610nm": "ch610", "705nm": "ch705",
                   "810nm": "ch810", "940nm": "ch940"}
KEY_CHANNELS    = ["ch610", "ch705", "ch810", "ch940"]


# ═════════════════════════════════════════════════════════════════════════════
# PART 1 — DATA LOADING
# ═════════════════════════════════════════════════════════════════════════════

def load_pool_l_file(filepath):
    """Identical to step0. Returns (DataFrame, fmt) or (None, None)."""
    fname = os.path.basename(filepath)
    ext   = os.path.splitext(filepath)[1].lower()
    try:
        if ext == ".xlsx":
            df = pd.read_excel(filepath, engine="openpyxl")
            if any(c not in df.columns for c in WL_COLUMN_MAP):
                warnings.warn(f"[Pool L] {fname}: missing wavelength cols — skipping.")
                return None, None
            df = df[list(WL_COLUMN_MAP)].rename(columns=WL_COLUMN_MAP)
            fmt = "B"
        elif ext == ".csv":
            df = pd.read_csv(filepath)
            if df.empty:
                return None, None
            first = df.columns[0].strip().lower()
            if first == "timestamp":
                if any(c not in df.columns for c in CSV_CHANNEL_MAP):
                    warnings.warn(f"[Pool L] {fname}: missing ch cols — skipping.")
                    return None, None
                df = df[list(CSV_CHANNEL_MAP)].rename(columns=CSV_CHANNEL_MAP)
                fmt = "A"
            elif "610nm" in df.columns:
                if any(c not in df.columns for c in WL_COLUMN_MAP):
                    warnings.warn(f"[Pool L] {fname}: missing wl cols — skipping.")
                    return None, None
                df = df[list(WL_COLUMN_MAP)].rename(columns=WL_COLUMN_MAP)
                fmt = "C"
            else:
                warnings.warn(f"[Pool L] {fname}: unrecognized columns — skipping.")
                return None, None
        else:
            return None, None
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        return (None, None) if df.empty else (df, fmt)
    except Exception as e:
        warnings.warn(f"[Pool L] {fname}: {e} — skipping.")
        return None, None


def load_pool_u_file(filepath):
    """Identical to step0. Returns DataFrame or None."""
    fname = os.path.basename(filepath)
    try:
        df = pd.read_csv(filepath)
        if df.empty or df.columns[0].strip().lower() != "timestamp":
            return None
        if any(c not in df.columns for c in CSV_CHANNEL_MAP):
            warnings.warn(f"[Pool U] {fname}: missing cols — skipping.")
            return None
        df = df[list(CSV_CHANNEL_MAP)].rename(columns=CSV_CHANNEL_MAP)
        df = df.apply(pd.to_numeric, errors="coerce").dropna()
        return None if df.empty else df
    except Exception as e:
        warnings.warn(f"[Pool U] {fname}: {e} — skipping.")
        return None


def resample_to_W(arr, target_w):
    n = len(arr)
    if n == target_w:
        return arr.copy()
    idx = np.linspace(0, n - 1, target_w).astype(int)
    return arr[idx]


def tile_pool_u(df, target_w):
    n = len(df)
    n_win = n // target_w
    if n_win == 0:
        return None
    arr = df[KEY_CHANNELS].values[: n_win * target_w].astype(np.float64)
    return arr.reshape(n_win, target_w, N_CH)


def load_all_data():
    """
    Returns:
        X_L : (N_L, W, 4)  float64
        Y_L : (N_L,)       int  — class labels (0=Stable, 1=Changing)
        X_U : (N_U, W, 4)  float64
        fnames_L : list of filenames (for label matching)
    """
    print("\n" + "=" * 65)
    print("PART 1 — Loading data")
    print("=" * 65)

    # ── Labels CSV ───────────────────────────────────────────────────────────
    if not os.path.exists(LABELS_CSV):
        print(f"\n  ERROR: '{LABELS_CSV}' not found.")
        print("  Please create labels.csv in the project root with columns:")
        print("      filename, class_label  (0=Stable, 1=Changing)")
        print("  Example:")
        print("      session_01.csv, 0")
        print("      session_02.xlsx, 1")
        sys.exit(1)

    labels_df = pd.read_csv(LABELS_CSV)
    labels_df.columns = [c.strip() for c in labels_df.columns]
    labels_df["filename"]    = labels_df["filename"].str.strip()
    labels_df["class_label"] = pd.to_numeric(labels_df["class_label"], errors="coerce")
    label_map = dict(zip(labels_df["filename"], labels_df["class_label"].astype(int)))

    # ── Pool L ───────────────────────────────────────────────────────────────
    l_raw = []
    for fname in sorted(os.listdir(POOL_L_DIR)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in (".csv", ".xlsx"):
            continue
        df, fmt = load_pool_l_file(os.path.join(POOL_L_DIR, fname))
        if df is None:
            continue
        arr = df[KEY_CHANNELS].values.astype(np.float64)
        if fname not in label_map:
            warnings.warn(f"[Labels] '{fname}' not found in labels.csv — skipping.")
            continue
        l_raw.append((arr, fname, label_map[fname]))

    if not l_raw:
        raise RuntimeError("No labeled Pool L files matched labels.csv entries.")

    min_rows = min(len(a) for a, _, _ in l_raw)
    w_actual = min(min_rows, MAX_W)
    if w_actual < MIN_W:
        raise RuntimeError(f"Window size W={w_actual} < minimum {MIN_W}.")
    if w_actual != W:
        warnings.warn(f"Computed W={w_actual} differs from expected W={W}; using {w_actual}.")

    X_L      = np.stack([resample_to_W(a, w_actual) for a, _, _ in l_raw])
    Y_L      = np.array([y for _, _, y in l_raw], dtype=int)
    fnames_L = [f for _, f, _ in l_raw]

    # ── Pool U ───────────────────────────────────────────────────────────────
    u_chunks = []
    for fname in sorted(os.listdir(POOL_U_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        df = load_pool_u_file(os.path.join(POOL_U_DIR, fname))
        if df is None:
            continue
        chunk = tile_pool_u(df, w_actual)
        if chunk is not None and len(chunk) > 0:
            u_chunks.append(chunk)

    if not u_chunks:
        raise RuntimeError("No valid Pool U files found.")

    X_U = np.concatenate(u_chunks, axis=0)

    n_stable   = int((Y_L == 0).sum())
    n_changing = int((Y_L == 1).sum())
    print(f"\n  Pool L : {len(X_L)} windows  |  {n_stable} Stable / {n_changing} Changing")
    print(f"  Pool U : {len(X_U)} windows  (no labels)")
    print(f"  Window size W = {w_actual}")

    return X_L, Y_L, X_U


def compute_normalization_stats(X_L):
    """
    Compute per-channel mean and std from Pool L only.

    Parameters
    ----------
    X_L : (N_L, W, 4) float64

    Returns
    -------
    mu    : (4,) float64  — per-channel mean
    sigma : (4,) float64  — per-channel std
    """
    # Flatten to (N_L*W, 4) then compute stats per column
    flat  = X_L.reshape(-1, N_CH)         # (N_L*W, 4)
    mu    = flat.mean(axis=0)             # (4,)
    sigma = flat.std(axis=0) + 1e-8       # (4,)  guard div-by-zero

    print("\n  Normalization statistics (Pool L only):")
    for i, ch in enumerate(KEY_CHANNELS):
        print(f"    {ch}: mu={mu[i]:.4f}  sigma={sigma[i]:.4f}")

    return mu.astype(np.float64), sigma.astype(np.float64)


def normalize(X, mu, sigma):
    """(N, W, 4) → (N, W, 4) normalized."""
    return ((X - mu[None, None, :]) / sigma[None, None, :]).astype(np.float32)


def denormalize(X_norm, mu, sigma):
    """(N, W, 4) or (W, 4) normalized → original units."""
    if X_norm.ndim == 2:
        return (X_norm * sigma[None, :] + mu[None, :]).astype(np.float32)
    return (X_norm * sigma[None, None, :] + mu[None, None, :]).astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# PART 2 — NOISE SCHEDULE
# ═════════════════════════════════════════════════════════════════════════════

def build_alphas_bar(total_t=T, s=S_COSINE):
    """Cosine schedule (Nichol & Dhariwal 2021). Returns np.ndarray (T+1,)."""
    t_arr = np.arange(total_t + 1, dtype=np.float64)
    f     = np.cos((t_arr / total_t + s) / (1.0 + s) * math.pi / 2.0) ** 2
    return (f / f[0]).astype(np.float32)


def forward_diffuse(x, t_val, alphas_bar):
    """Single-sample forward diffusion. x: np array any shape. Returns (x_t, eps)."""
    a   = float(alphas_bar[t_val])
    eps = np.random.randn(*x.shape).astype(np.float32)
    return (math.sqrt(a) * x + math.sqrt(1.0 - a) * eps).astype(np.float32), eps


def forward_diffuse_batch(x_batch, t_batch, alphas_bar, rng):
    """
    Vectorised forward diffusion.
    x_batch : (B, W, 4)  float64
    t_batch : (B,)       int
    Returns  : (x_t, eps)  both (B, W, 4) float32
    """
    a   = alphas_bar[t_batch].astype(np.float64)   # (B,)
    a_r = a[:, None, None]
    eps = rng.standard_normal(x_batch.shape).astype(np.float32)
    x_t = (np.sqrt(a_r) * x_batch + np.sqrt(1.0 - a_r) * eps).astype(np.float32)
    return x_t, eps


# ═════════════════════════════════════════════════════════════════════════════
# PART 3 — 1D UNET ARCHITECTURE
# ═════════════════════════════════════════════════════════════════════════════

def sinusoidal_embedding(timesteps, dim, device):
    """Sinusoidal positional embedding for integer timesteps. (B,) → (B, dim)."""
    half = dim // 2
    emb  = math.log(10000) / max(half - 1, 1)
    emb  = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * -emb)
    emb  = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)   # (B, half)
    return torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)  # (B, dim)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: gamma*h + beta, conditioned on cond."""
    def __init__(self, channels, cond_dim):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels)

    def forward(self, h, cond):
        # h: (B, C, L)  cond: (B, cond_dim)
        params        = self.proj(cond)               # (B, 2C)
        gamma, beta   = params.chunk(2, dim=-1)       # (B, C) each
        return gamma.unsqueeze(-1) * h + beta.unsqueeze(-1)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim, stride=1):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3,
                              padding=1, stride=stride)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act  = nn.SiLU()
        self.film = FiLM(out_ch, cond_dim)

    def forward(self, x, cond):
        h = self.act(self.norm(self.conv(x)))
        return self.film(h, cond)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch, cond_dim):
        super().__init__()
        self.up   = nn.ConvTranspose1d(in_ch, out_ch,
                                       kernel_size=4, stride=2, padding=1)
        self.conv = nn.Conv1d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act  = nn.SiLU()
        self.film = FiLM(out_ch, cond_dim)

    def forward(self, x, skip, cond):
        h = self.up(x)
        h = torch.cat([h, skip], dim=1)
        h = self.act(self.norm(self.conv(h)))
        return self.film(h, cond)


class DiffusionUNet1D(nn.Module):
    """
    Lightweight 1D UNet with FiLM conditioning.
    Input  : (B, 4, 80)  noisy window, channels first
    Output : (B, 4, 80)  predicted noise
    """
    T_EMB_DIM = 128
    C_EMB_DIM = 32
    COND_DIM  = 160   # T_EMB_DIM + C_EMB_DIM

    def __init__(self):
        super().__init__()
        td, cd, cond = self.T_EMB_DIM, self.C_EMB_DIM, self.COND_DIM

        # Timestep embedding: sinusoidal → linear → SiLU → linear
        self.t_proj = nn.Sequential(
            nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td)
        )
        # Class embedding: 3 tokens (0=Stable, 1=Changing, 2=null/CFG)
        self.c_emb  = nn.Embedding(3, cd)
        self.c_proj = nn.Linear(cd, cd)
        # Conditioning projection: (td + cd) → cond_dim
        self.cond_proj = nn.Linear(td + cd, cond)

        # Encoder
        self.enc1 = EncoderBlock(4,   64,  cond, stride=1)   # 80 → 80
        self.enc2 = EncoderBlock(64,  128, cond, stride=2)   # 80 → 40
        self.enc3 = EncoderBlock(128, 256, cond, stride=2)   # 40 → 20

        # Bottleneck
        self.bottleneck = EncoderBlock(256, 256, cond, stride=1)  # 20 → 20

        # Decoder
        self.dec1 = DecoderBlock(256, 128, 128, cond)   # 20 → 40, skip from enc2
        self.dec2 = DecoderBlock(128,  64,  64, cond)   # 40 → 80, skip from enc1

        # Output projection
        self.out_conv = nn.Conv1d(64, 4, kernel_size=1)

    def _cond(self, t, c):
        t_emb  = self.t_proj(sinusoidal_embedding(t, self.T_EMB_DIM, t.device))
        c_emb  = self.c_proj(self.c_emb(c))
        return self.cond_proj(torch.cat([t_emb, c_emb], dim=-1))

    def forward(self, x, t, c):
        cond = self._cond(t, c)          # (B, 160)
        s1   = self.enc1(x,  cond)       # (B,  64, 80)
        s2   = self.enc2(s1, cond)       # (B, 128, 40)
        s3   = self.enc3(s2, cond)       # (B, 256, 20)
        h    = self.bottleneck(s3, cond) # (B, 256, 20)
        h    = self.dec1(h,  s2, cond)  # (B, 128, 40)
        h    = self.dec2(h,  s1, cond)  # (B,  64, 80)
        return self.out_conv(h)          # (B,   4, 80)


# ═════════════════════════════════════════════════════════════════════════════
# PART 4 — TRAINING
# ═════════════════════════════════════════════════════════════════════════════

def train(X_L, Y_L, X_U, alphas_bar):
    print("\n" + "=" * 65)
    print("PART 4 — Training diffusion model")
    print("=" * 65)
    print(f"  Device       : {DEVICE}")
    print(f"  Epochs       : {N_EPOCHS}   |   LR : {LR}   |   Batch : {BATCH_SIZE}")
    print(f"  T_L_MAX={T_L_MAX}  T_U_MAX={T_U_MAX}  CFG_dropout={CFG_DROPOUT}")

    model = DiffusionUNet1D().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters : {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=N_EPOCHS, eta_min=1e-6)
    rng       = np.random.default_rng(42)

    N_L, N_U   = len(X_L), len(X_U)
    n_L_batch  = int(BATCH_SIZE * LABELED_FRAC)          # 6
    n_U_batch  = BATCH_SIZE - n_L_batch                   # 10
    n_steps    = max(math.ceil(N_U / n_U_batch),
                     math.ceil(N_L / n_L_batch))

    best_loss  = float("inf")
    best_path  = os.path.join(OUTPUT_DIR, "diffusion_model_best.pt")
    final_path = os.path.join(OUTPUT_DIR, "diffusion_model_final.pt")

    loss_history   = []
    L_loss_history = []
    U_loss_history = []

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        ep_loss = ep_L = ep_U = 0.0

        for _ in range(n_steps):
            # ── Sample indices ────────────────────────────────────────────────
            Li = rng.choice(N_L, n_L_batch, replace=(N_L < n_L_batch))
            Ui = rng.choice(N_U, n_U_batch, replace=(N_U < n_U_batch))

            # ── Pool L: t ∈ [1, T_L_MAX], real label + CFG dropout ───────────
            t_L  = rng.integers(1, T_L_MAX + 1, size=n_L_batch)
            xL_t, eps_L = forward_diffuse_batch(X_L[Li], t_L, alphas_bar, rng)
            c_L  = Y_L[Li].copy()
            c_L[rng.random(n_L_batch) < CFG_DROPOUT] = 2   # null token

            # ── Pool U: t ∈ [1, T_U_MAX], always null token ──────────────────
            t_U  = rng.integers(1, T_U_MAX + 1, size=n_U_batch)
            xU_t, eps_U = forward_diffuse_batch(X_U[Ui], t_U, alphas_bar, rng)
            c_U  = np.full(n_U_batch, 2, dtype=int)

            # ── Concatenate and move to device ────────────────────────────────
            # Transpose (B, W, 4) → (B, 4, W) for Conv1d
            def to_t(arr):
                return torch.tensor(arr.transpose(0, 2, 1),
                                    dtype=torch.float32, device=DEVICE)

            x_t_all  = torch.cat([to_t(xL_t), to_t(xU_t)], dim=0)
            eps_all  = torch.cat([to_t(eps_L), to_t(eps_U)], dim=0)
            t_all    = torch.tensor(np.concatenate([t_L, t_U]),
                                    dtype=torch.long, device=DEVICE)
            c_all    = torch.tensor(np.concatenate([c_L, c_U]),
                                    dtype=torch.long, device=DEVICE)

            # ── Forward + loss ────────────────────────────────────────────────
            optimizer.zero_grad()
            eps_pred = model(x_t_all, t_all, c_all)

            loss   = F.mse_loss(eps_pred, eps_all)
            loss_L = F.mse_loss(eps_pred[:n_L_batch], eps_all[:n_L_batch])
            loss_U = F.mse_loss(eps_pred[n_L_batch:], eps_all[n_L_batch:])

            loss.backward()
            optimizer.step()

            ep_loss += loss.item()
            ep_L    += loss_L.item()
            ep_U    += loss_U.item()

        ep_loss /= n_steps
        ep_L    /= n_steps
        ep_U    /= n_steps

        loss_history.append(ep_loss)
        L_loss_history.append(ep_L)
        U_loss_history.append(ep_U)

        if ep_loss < best_loss:
            best_loss = ep_loss
            torch.save(model.state_dict(), best_path)

        scheduler.step()

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}/{N_EPOCHS}  "
                  f"loss={ep_loss:.4f}  "
                  f"L_loss={ep_L:.4f}  "
                  f"U_loss={ep_U:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

        if epoch == 50 and loss_history[-1] >= loss_history[0] * 0.99:
            print("  WARNING: Loss not decreasing. "
                  "Check normalization and architecture.")

    torch.save(model.state_dict(), final_path)
    print(f"\n  Best model  → {best_path}  (loss={best_loss:.4f})")
    print(f"  Final model → {final_path}")

    # ── Loss curve figure ─────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs_x = np.arange(1, N_EPOCHS + 1)
    ax.plot(epochs_x, loss_history,   color="steelblue",  lw=1.5, label="Total loss")
    ax.plot(epochs_x, L_loss_history, color="green",      lw=1.2,
            linestyle="--", label="Pool L loss")
    ax.plot(epochs_x, U_loss_history, color="darkorange", lw=1.2,
            linestyle="--", label="Pool U loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title("Step 1 — Diffusion Model Training Loss")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2a_training_loss.png"), dpi=150)
    plt.close(fig)
    print(f"  Loss curve  → {os.path.join(OUTPUT_DIR, 'figure2a_training_loss.png')}")

    # Load best weights for inference
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    return model


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS — Feature extraction & MMD
# ═════════════════════════════════════════════════════════════════════════════

FEAT_COLS = ["feat_940", "feat_610", "feat_705", "feat_diff_940_810"]

# Pool U within-window std from Step 0: [ch610, ch705, ch810, ch940]
_U_WW_STD = np.array([119.2, 1.89, 19.6, 6.7])

# Augmentation noise std for 4 engineered features [feat_940, feat_610,
# feat_705, feat_diff_940_810], scaled to std of the sample mean over W steps.
_SIGMA_AUG = np.array([
    _U_WW_STD[3],
    _U_WW_STD[0],
    _U_WW_STD[1],
    np.sqrt(_U_WW_STD[3]**2 + _U_WW_STD[2]**2),
]) / np.sqrt(W)


def extract_features(window_raw):
    """
    Extract 4 engineered features from a raw NIR window.
    window_raw : (W, 4) — columns [ch610, ch705, ch810, ch940]
    Returns    : (4,) float64 [feat_940, feat_610, feat_705, feat_diff_940_810]
    """
    ch610 = window_raw[:, 0]
    ch705 = window_raw[:, 1]
    ch810 = window_raw[:, 2]
    ch940 = window_raw[:, 3]
    return np.array([ch940.mean(), ch610.mean(), ch705.mean(),
                     (ch940 - ch810).mean()], dtype=np.float64)


def _rbf_mmd2(X, Y, gamma):
    """Unbiased MMD² with RBF kernel."""
    n, m = len(X), len(Y)
    X = X.astype(np.float64);  Y = Y.astype(np.float64)
    xx = np.dot(X, X.T);  yy = np.dot(Y, Y.T);  xy = np.dot(X, Y.T)
    sx = np.diag(xx);  sy = np.diag(yy)
    K_XX = np.exp(-gamma * np.maximum(sx[:, None] + sx[None, :] - 2*xx, 0))
    K_YY = np.exp(-gamma * np.maximum(sy[:, None] + sy[None, :] - 2*yy, 0))
    K_XY = np.exp(-gamma * np.maximum(sx[:, None] + sy[None, :] - 2*xy, 0))
    np.fill_diagonal(K_XX, 0.0);  np.fill_diagonal(K_YY, 0.0)
    return float(K_XX.sum()/(n*(n-1)) + K_YY.sum()/(m*(m-1)) - 2.0*K_XY.mean())


def _median_gamma(X, Y):
    rng_g    = np.random.default_rng(0)
    combined = np.vstack([X, Y]).astype(np.float64)
    if len(combined) > 1000:
        combined = combined[rng_g.choice(len(combined), 1000, replace=False)]
    norms = np.sum(combined**2, axis=1)
    sq    = np.maximum(norms[:, None] + norms[None, :] - 2*np.dot(combined, combined.T), 0)
    med   = np.median(sq[np.triu_indices(len(combined), k=1)])
    return 1.0 / (2.0 * med) if med > 1e-10 else 1.0


def _load_gamma_from_step0():
    p = os.path.join(OUTPUT_DIR, "step0c_mmd.txt")
    if not os.path.isfile(p):
        return None
    with open(p) as f:
        for line in f:
            if "gamma" in line.lower():
                parts = line.replace(":", " ").replace("=", " ").split()
                for i, tok in enumerate(parts):
                    if tok.lower() == "gamma" and i + 1 < len(parts):
                        try:
                            return float(parts[i + 1])
                        except ValueError:
                            pass
    return None


# ═════════════════════════════════════════════════════════════════════════════
# PART 5 — DDIM SAMPLING + SYNTHETIC GENERATION
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def ddim_sample(model, x_noised, t_start, class_token, alphas_bar,
                n_steps=DDIM_STEPS, guidance_w=GUIDANCE_W, device=DEVICE):
    """
    Deterministic DDIM reverse process (eta=0) with classifier-free guidance.

    x_noised    : (1, 4, 80) torch tensor, already noised to t_start
    class_token : int  0=Stable, 1=Changing
    Returns     : (1, 4, 80) torch tensor in normalized space
    """
    model.eval()
    x    = x_noised.float().to(device)                           # (1, 4, 80)
    null = torch.tensor([2],           dtype=torch.long, device=device)
    c    = torch.tensor([class_token], dtype=torch.long, device=device)

    # Decreasing schedule: t_start → 1 inclusive (n_steps points)
    timesteps = np.linspace(t_start, 1, n_steps, dtype=int)

    for i in range(len(timesteps) - 1):
        t_curr = int(timesteps[i])
        t_prev = int(timesteps[i + 1])
        t_in   = torch.tensor([t_curr], dtype=torch.long, device=device)

        eps_uncond = model(x, t_in, null)
        eps_cond   = model(x, t_in, c)
        eps_guided = eps_uncond + guidance_w * (eps_cond - eps_uncond)

        a_curr  = float(alphas_bar[t_curr])
        a_prev  = float(alphas_bar[t_prev])
        x0_pred = (x - math.sqrt(1.0 - a_curr) * eps_guided) / math.sqrt(a_curr)
        x       = math.sqrt(a_prev) * x0_pred + math.sqrt(1.0 - a_prev) * eps_guided

    return x   # (1, 4, 80) normalized


def generate_synthetic(model, X_U, alphas_bar, mu, sigma):
    """
    For each Pool U window (raw units), normalize → noise → DDIM denoise for
    class 0 and 1 → denormalize → extract 4 engineered features.

    Returns
    -------
    syn_df          : DataFrame  (FEAT_COLS + class_label, guidance_w, source_window_idx)
    syn_windows_raw : (N_syn, W, 4) float32  raw denormalized windows
    """
    print(f"\n  Generating synthetic samples (guidance_w={GUIDANCE_W}) …")
    rng_gen  = np.random.default_rng(42)
    records  = []
    win_list = []

    for i, x_u_raw in enumerate(X_U):
        # 1. Normalize and reshape to (1, 4, W) for model
        x_u_norm = ((x_u_raw - mu[None, :]) / sigma[None, :]).astype(np.float32)
        x_u_t    = torch.tensor(x_u_norm.T[None])                 # (1, 4, W)

        # 2. Add noise to T_U_MAX
        a_t      = float(alphas_bar[T_U_MAX])
        eps_init = torch.tensor(
            rng_gen.standard_normal(x_u_t.shape).astype(np.float32))
        x_noised = math.sqrt(a_t) * x_u_t + math.sqrt(1.0 - a_t) * eps_init

        # 3. Denoise for each class
        for c in [0, 1]:
            x_gen_t   = ddim_sample(model, x_noised, T_U_MAX, c, alphas_bar)
            # (1, 4, W) → (W, 4) → raw units
            x_gen_np  = x_gen_t.squeeze(0).cpu().numpy().T         # (W, 4)
            x_gen_raw = (x_gen_np * sigma[None, :] + mu[None, :]).astype(np.float32)

            # 4. Extract engineered features
            feat = extract_features(x_gen_raw)

            records.append({
                FEAT_COLS[0]:        float(feat[0]),
                FEAT_COLS[1]:        float(feat[1]),
                FEAT_COLS[2]:        float(feat[2]),
                FEAT_COLS[3]:        float(feat[3]),
                "class_label":       c,
                "guidance_w":        GUIDANCE_W,
                "source_window_idx": i,
            })
            win_list.append(x_gen_raw)

        if (i + 1) % 50 == 0 or (i + 1) == len(X_U):
            print(f"    {i + 1}/{len(X_U)} windows processed …")

    syn_df          = pd.DataFrame(records)
    syn_windows_raw = np.stack(win_list, axis=0)   # (N_syn, W, 4)

    n_c0 = int((syn_df["class_label"] == 0).sum())
    n_c1 = int((syn_df["class_label"] == 1).sum())
    print(f"\n  Synthetic samples: {len(syn_df)}  (class 0: {n_c0}, class 1: {n_c1})")
    return syn_df, syn_windows_raw


# ═════════════════════════════════════════════════════════════════════════════
# PART 5b — MMD VALIDATION
# ═════════════════════════════════════════════════════════════════════════════

def mmd_validation(X_L, X_U, syn_windows_raw):
    """
    Compute MMD²: Pool U vs Pool L (baseline), Synthetic vs Pool L,
    Synthetic vs Pool U. Uses flat (N, W*4) channel-major representations.
    """
    print("\n" + "=" * 65)
    print("PART 5b — MMD Validation")
    print("=" * 65)

    def flat(X):
        return X.astype(np.float64).transpose(0, 2, 1).reshape(len(X), -1)

    X_L_f   = flat(X_L)
    X_U_f   = flat(X_U)
    X_syn_f = flat(syn_windows_raw)

    gamma = _load_gamma_from_step0()
    if gamma is None:
        print("  (step0c_mmd.txt not found — recomputing gamma from Pool L + Pool U)")
        gamma = _median_gamma(X_L_f, X_U_f)
    print(f"  gamma = {gamma:.6e}")

    mmd_UL = _rbf_mmd2(X_U_f,   X_L_f, gamma)
    mmd_SL = _rbf_mmd2(X_syn_f, X_L_f, gamma)
    mmd_SU = _rbf_mmd2(X_syn_f, X_U_f, gamma)

    ok_SL = mmd_SL < mmd_UL
    ok_SU = mmd_SU > mmd_SL

    w = 54   # inner box width
    lines = [
        "╔" + "═"*w + "╗",
        "║" + "  MMD² VALIDATION — Generation Quality".center(w) + "║",
        "╠" + "═"*w + "╣",
        "║" + f"  MMD²(Pool U, Pool L)   — baseline domain gap  : {mmd_UL:.4f}".ljust(w) + "║",
        "║" + f"  MMD²(Synthetic, Pool L) — target (want small) : {mmd_SL:.4f}".ljust(w) + "║",
        "║" + f"  MMD²(Synthetic, Pool U) — target (want large) : {mmd_SU:.4f}".ljust(w) + "║",
        "╠" + "═"*w + "╣",
        "║" + "  Success criterion:".ljust(w) + "║",
        "║" + f"  MMD²(Syn,L) < MMD²(U,L)   → {'YES' if ok_SL else 'NO'}".ljust(w) + "║",
        "║" + f"  MMD²(Syn,U) > MMD²(Syn,L) → {'YES' if ok_SU else 'NO'}".ljust(w) + "║",
        "╚" + "═"*w + "╝",
    ]
    for ln in lines:
        print(ln)

    txt_path = os.path.join(OUTPUT_DIR, "step1_mmd_validation.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n  Saved → {txt_path}")
    return {"mmd_UL": mmd_UL, "mmd_SL": mmd_SL, "mmd_SU": mmd_SU}


# ═════════════════════════════════════════════════════════════════════════════
# PART 6 — DOWNSTREAM EVALUATION
# ═════════════════════════════════════════════════════════════════════════════

def _metrics(Y_real, y_pred):
    acc = accuracy_score(Y_real, y_pred)
    cm  = confusion_matrix(Y_real, y_pred, labels=[0, 1])
    tn = fp = fn = tp = 0
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return float(acc), float(sens), float(spec)


def evaluate(X_real, Y_real, syn_df):
    """
    LOO experiments A, B (classical aug), C (skipped), D1/D2/D3 (diffusion aug).

    X_real : (N, 4) engineered features from Pool L in raw signal units
    Y_real : (N,) int labels
    syn_df : DataFrame with FEAT_COLS + 'class_label'
    """
    print("\n" + "=" * 65)
    print("PART 6 — Downstream evaluation (LOO logistic regression)")
    print("=" * 65)

    loo    = LeaveOneOut()
    rng    = np.random.default_rng(42)
    N      = len(X_real)
    clf_kw = dict(max_iter=1000, C=1.0, random_state=42, solver="lbfgs")

    X_syn = syn_df[FEAT_COLS].values.astype(np.float64)
    y_syn = syn_df["class_label"].values.astype(int)

    # ── A: Real only ──────────────────────────────────────────────────────────
    y_pred = np.zeros(N, dtype=int)
    for tr, te in loo.split(X_real):
        clf = LogisticRegression(**clf_kw)
        if len(np.unique(Y_real[tr])) < 2:
            y_pred[te] = Y_real[tr[0]];  continue
        clf.fit(X_real[tr], Y_real[tr])
        y_pred[te] = clf.predict(X_real[te])
    acc_A, sens_A, spec_A = _metrics(Y_real, y_pred)
    print(f"  A — Real only (baseline)              "
          f"acc={acc_A:.3f}  sens={sens_A:.3f}  spec={spec_A:.3f}")

    # ── B: Classical Gaussian augmentation ───────────────────────────────────
    y_pred = np.zeros(N, dtype=int)
    for tr, te in loo.split(X_real):
        Xtr, ytr = X_real[tr], Y_real[tr]
        noise    = rng.standard_normal((len(Xtr) * 5, 4)) * _SIGMA_AUG
        Xtr_all  = np.vstack([Xtr, np.tile(Xtr, (5, 1)) + noise])
        ytr_all  = np.concatenate([ytr, np.tile(ytr, 5)])
        clf = LogisticRegression(**clf_kw)
        if len(np.unique(ytr_all)) < 2:
            y_pred[te] = ytr[0];  continue
        clf.fit(Xtr_all, ytr_all)
        y_pred[te] = clf.predict(X_real[te])
    acc_B, sens_B, spec_B = _metrics(Y_real, y_pred)
    print(f"  B — Classical augmentation (5×Gauss)  "
          f"acc={acc_B:.3f}  sens={sens_B:.3f}  spec={spec_B:.3f}")

    print("  C — Skipped — reserved for future work on direct domain adaptation.")

    # ── D1 / D2 / D3: Diffusion augmentation ─────────────────────────────────
    d_rows = []
    for label, cap in [("D1 (2×=96 syn)",  96),
                       ("D2 (3×=144 syn)", 144),
                       ("D3 (all syn)",    len(X_syn))]:
        y_pred = np.zeros(N, dtype=int)
        for tr, te in loo.split(X_real):
            Xtr, ytr = X_real[tr], Y_real[tr]
            n_pick   = min(cap, len(X_syn))
            idx      = rng.choice(len(X_syn), n_pick, replace=False)
            Xtr_all  = np.vstack([Xtr, X_syn[idx]])
            ytr_all  = np.concatenate([ytr, y_syn[idx]])
            clf = LogisticRegression(**clf_kw)
            if len(np.unique(ytr_all)) < 2:
                y_pred[te] = ytr[0];  continue
            clf.fit(Xtr_all, ytr_all)
            y_pred[te] = clf.predict(X_real[te])
        acc, sens, spec = _metrics(Y_real, y_pred)
        d_rows.append((label, acc, sens, spec))
        print(f"  {label:<38s}  acc={acc:.3f}  sens={sens:.3f}  spec={spec:.3f}")

    # ── Build results DataFrame ───────────────────────────────────────────────
    rows = [
        {"experiment": "A — Real only (baseline)",   "accuracy": acc_A, "sensitivity": sens_A, "specificity": spec_A},
        {"experiment": "B — Classical augmentation", "accuracy": acc_B, "sensitivity": sens_B, "specificity": spec_B},
        {"experiment": "C — Skipped",                "accuracy": float("nan"), "sensitivity": float("nan"), "specificity": float("nan")},
    ]
    for lbl, acc, sens, spec in d_rows:
        rows.append({"experiment": f"D {lbl}", "accuracy": acc,
                     "sensitivity": sens, "specificity": spec})

    results_df = pd.DataFrame(rows)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "step1_results.csv"), index=False)
    print(f"\n  Saved → {os.path.join(OUTPUT_DIR, 'step1_results.csv')}")

    # ── Formatted table ───────────────────────────────────────────────────────
    W_ = 34
    print("\n╔" + "═"*W_ + "╦" + "═"*9 + "╦" + "═"*10 + "╦" + "═"*9 + "╗")
    print("║" + "  DOWNSTREAM CLASSIFICATION RESULTS".center(W_)
          + "║" + " LOO Acc ".center(9) + "║" + " Sens(C1) ".center(10)
          + "║" + " Spec(C0)".center(9) + "║")
    print("╠" + "═"*W_ + "╬" + "═"*9 + "╬" + "═"*10 + "╬" + "═"*9 + "╣")
    for r in rows:
        a  = f"{r['accuracy']:.3f}"    if not math.isnan(r['accuracy'])    else "  —  "
        s1 = f"{r['sensitivity']:.3f}" if not math.isnan(r['sensitivity']) else "   —  "
        s0 = f"{r['specificity']:.3f}" if not math.isnan(r['specificity']) else "  —  "
        print("║" + f"  {r['experiment']}".ljust(W_)
              + "║" + a.center(9) + "║" + s1.center(10) + "║" + s0.center(9) + "║")
    print("╚" + "═"*W_ + "╩" + "═"*9 + "╩" + "═"*10 + "╩" + "═"*9 + "╝")

    return results_df


# ═════════════════════════════════════════════════════════════════════════════
# PART 7 — VISUALIZATIONS
# ═════════════════════════════════════════════════════════════════════════════

def visualize(X_L, Y_L, X_U, syn_df, mmd_res):
    print("\n" + "=" * 65)
    print("PART 7 — Visualization")
    print("=" * 65)

    # ── Figure 2c: PCA in 4-feature space ─────────────────────────────────────
    X_L_feat  = np.stack([extract_features(X_L[i]) for i in range(len(X_L))])
    X_U_feat  = np.stack([extract_features(X_U[i]) for i in range(len(X_U))])
    X_syn_f   = syn_df[FEAT_COLS].values
    syn_lbl   = syn_df["class_label"].values

    all_feat = np.vstack([X_L_feat, X_U_feat, X_syn_f]).astype(np.float64)
    pca      = PCA(n_components=2, random_state=42)
    proj     = pca.fit_transform(all_feat)
    ev       = pca.explained_variance_ratio_ * 100

    nL, nU  = len(X_L_feat), len(X_U_feat)
    L_p = proj[:nL];  U_p = proj[nL:nL+nU];  S_p = proj[nL+nU:]
    m0  = syn_lbl == 0;  m1 = syn_lbl == 1

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(L_p[:,0], L_p[:,1], c="steelblue",  marker="o",
               alpha=0.85, s=60,  label=f"Real Pool L (n={nL})", zorder=4)
    ax.scatter(U_p[:,0], U_p[:,1], c="darkorange", marker=".",
               alpha=0.35, s=25, label=f"Real Pool U (n={nU})", zorder=2)
    ax.scatter(S_p[m0,0], S_p[m0,1], c="green", marker="^",
               alpha=0.55, s=30, label=f"Synthetic class 0 (n={m0.sum()})", zorder=3)
    ax.scatter(S_p[m1,0], S_p[m1,1], c="red",   marker="^",
               alpha=0.55, s=30, label=f"Synthetic class 1 (n={m1.sum()})", zorder=3)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% var)")
    ax.set_title("Feature Space: Real vs Synthetic Samples")
    ax.legend(fontsize=8)
    plt.tight_layout()
    p2c = os.path.join(OUTPUT_DIR, "figure2c_feature_pca.png")
    fig.savefig(p2c, dpi=150);  plt.close(fig)
    print(f"  Saved → {p2c}")

    # ── Figure 2d: MMD validation bar chart ───────────────────────────────────
    mmd_lbls = ["MMD²(U,L)\nBaseline", "MMD²(Syn,L)\nTarget↓", "MMD²(Syn,U)\nTarget↑"]
    mmd_vals = [mmd_res["mmd_UL"], mmd_res["mmd_SL"], mmd_res["mmd_SU"]]
    clrs     = ["tomato", "mediumseagreen", "darkorange"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(mmd_lbls, mmd_vals, color=clrs, alpha=0.85, edgecolor="white")
    ax.axhline(mmd_res["mmd_UL"], color="tomato", linestyle="--", lw=1.5,
               label=f"Baseline {mmd_res['mmd_UL']:.4f}")
    for bar, v in zip(bars, mmd_vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + max(mmd_vals)*0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("MMD²")
    ax.set_title("Generation Quality: MMD Validation")
    ax.legend(fontsize=9)
    plt.tight_layout()
    p2d = os.path.join(OUTPUT_DIR, "figure2d_mmd_validation.png")
    fig.savefig(p2d, dpi=150);  plt.close(fig)
    print(f"  Saved → {p2d}")

    # ── Figure 2b: Results bar chart ──────────────────────────────────────────
    res_path = os.path.join(OUTPUT_DIR, "step1_results.csv")
    if os.path.isfile(res_path):
        res_df = pd.read_csv(res_path)
        res_df = res_df[res_df["experiment"] != "C — Skipped"].copy()
        exps   = res_df["experiment"].tolist()
        x      = np.arange(len(exps))
        bw     = 0.25
        mcols  = ["steelblue", "darkorange", "mediumseagreen"]
        met    = {"Accuracy": "accuracy", "Sensitivity": "sensitivity",
                  "Specificity": "specificity"}

        fig, ax = plt.subplots(figsize=(12, 6))
        for j, (name, col) in enumerate(met.items()):
            vals = [float(v) if not (isinstance(v, float) and math.isnan(v))
                    else 0.0 for v in res_df[col]]
            ax.bar(x + j*bw, vals, bw, label=name, color=mcols[j], alpha=0.85)
        ax.axhline(0.5, color="red", linestyle="--", lw=1.5, label="Chance (0.5)")
        ax.set_xticks(x + bw)
        short = [e.split("—")[0].strip() for e in exps]
        ax.set_xticklabels(short, rotation=15, ha="right", fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.set_title("Downstream Classification: Real vs Augmented")
        ax.legend(fontsize=9)
        plt.tight_layout()
        p2b = os.path.join(OUTPUT_DIR, "figure2b_results.png")
        fig.savefig(p2b, dpi=150);  plt.close(fig)
        print(f"  Saved → {p2b}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║" + " STEP 1 — Semi-supervised Diffusion Model".center(63) + "║")
    print("╚" + "═" * 63 + "╝")

    np.random.seed(42)
    torch.manual_seed(42)

    # ── Noise schedule ────────────────────────────────────────────────────────
    alphas_bar = build_alphas_bar(T, S_COSINE)
    print(f"\n  Noise schedule: cosine  T={T}  s={S_COSINE}")
    print(f"  alpha_bar[{T_L_MAX}]={alphas_bar[T_L_MAX]:.4f}  "
          f"alpha_bar[{T_U_MAX}]={alphas_bar[T_U_MAX]:.4f}")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\nPlease ensure labels.csv exists with columns: filename, class_label\n")
    X_L, Y_L, X_U = load_all_data()

    # ── Normalization ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("PART 1b — Normalization")
    print("=" * 65)

    stats_path = os.path.join(OUTPUT_DIR, "normalization_stats.npz")
    if os.path.isfile(stats_path):
        s = np.load(stats_path)
        mu, sigma = s["mu"], s["sigma"]
        print(f"  Loaded stats from {stats_path}")
        for i, ch in enumerate(KEY_CHANNELS):
            print(f"    {ch}: mu={mu[i]:.4f}  sigma={sigma[i]:.4f}")
    else:
        mu, sigma = compute_normalization_stats(X_L)
        np.savez(stats_path, mu=mu, sigma=sigma,
                 channel_names=np.array(KEY_CHANNELS))
        print(f"  Stats saved → {stats_path}")

    X_L_norm = normalize(X_L, mu, sigma)
    X_U_norm = normalize(X_U, mu, sigma)
    ch940_L  = X_L_norm[:, :, 3].ravel()
    ch940_U  = X_U_norm[:, :, 3].ravel()
    print(f"  Pool L normalized: ch940 mean={ch940_L.mean():.4f}  std={ch940_L.std():.4f}")
    print(f"  Pool U normalized: ch940 mean={ch940_U.mean():.4f}  std={ch940_U.std():.4f}"
          "  (shifted — expected)")

    # ── Model: load checkpoint or train ──────────────────────────────────────
    best_path = os.path.join(OUTPUT_DIR, "diffusion_model_best.pt")
    if os.path.isfile(best_path):
        print(f"\n  Checkpoint found — skipping training.")
        model = DiffusionUNet1D().to(DEVICE)
        model.load_state_dict(torch.load(best_path, map_location=DEVICE))
        model.eval()
        print("  Model loaded from", best_path)
    else:
        print(f"\n  No checkpoint at {best_path} — training now.")
        model = train(X_L_norm, Y_L, X_U_norm, alphas_bar)

    # ── Part 5: Real feature extraction ──────────────────────────────────────
    print("\n" + "=" * 65)
    print("PART 5 — Feature extraction + DDIM generation")
    print("=" * 65)

    real_records = []
    for i in range(len(X_L)):
        feat = extract_features(X_L[i])
        real_records.append({
            FEAT_COLS[0]: float(feat[0]), FEAT_COLS[1]: float(feat[1]),
            FEAT_COLS[2]: float(feat[2]), FEAT_COLS[3]: float(feat[3]),
            "class_label": int(Y_L[i]),
            "filename":    f"pool_l_window_{i:04d}",
        })
    real_df = pd.DataFrame(real_records)
    real_path = os.path.join(OUTPUT_DIR, "real_labeled_features.csv")
    real_df.to_csv(real_path, index=False)
    print(f"  Real labeled features → {real_path}  ({len(real_df)} rows)")

    syn_df, syn_windows_raw = generate_synthetic(model, X_U, alphas_bar, mu, sigma)
    syn_df.to_csv(os.path.join(OUTPUT_DIR, "synthetic_labeled.csv"), index=False)
    print(f"  Synthetic dataset     → "
          f"{os.path.join(OUTPUT_DIR, 'synthetic_labeled.csv')}  ({len(syn_df)} rows)")

    # ── Part 5b: MMD validation ───────────────────────────────────────────────
    mmd_res = mmd_validation(X_L, X_U, syn_windows_raw)

    # ── Part 6: Downstream evaluation ────────────────────────────────────────
    X_real = real_df[FEAT_COLS].values.astype(np.float64)
    Y_real = real_df["class_label"].values.astype(int)
    evaluate(X_real, Y_real, syn_df)

    # ── Part 7: Visualization ─────────────────────────────────────────────────
    visualize(X_L, Y_L, X_U, syn_df, mmd_res)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("STEP 1 COMPLETE")
    print("=" * 65)
    print(f"  Synthetic samples : {len(syn_df)}")
    print(f"  Best model        : {best_path}")
    print(f"\n  Output files in {OUTPUT_DIR}/:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    {f}")
    print()


if __name__ == "__main__":
    main()
