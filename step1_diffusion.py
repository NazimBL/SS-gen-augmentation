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
# PART 5 — DDIM SAMPLING + SYNTHETIC GENERATION
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def ddim_sample(model, x_start, t_start, class_token, alphas_bar,
                n_steps=DDIM_STEPS, guidance_w=GUIDANCE_W):
    """
    Deterministic DDIM reverse process (eta=0) with classifier-free guidance.

    x_start    : (4, 80) torch tensor, already noised to t_start
    class_token: int  0=Stable, 1=Changing, 2=null
    Returns    : (4, 80) numpy float32 — generated clean window
    """
    model.eval()
    x   = x_start.unsqueeze(0).float().to(DEVICE)   # (1, 4, 80)
    null = torch.tensor([2],          dtype=torch.long, device=DEVICE)
    c    = torch.tensor([class_token], dtype=torch.long, device=DEVICE)

    t_seq = np.linspace(t_start, 0, n_steps + 1).astype(int)

    for i in range(len(t_seq) - 1):
        t_cur  = int(t_seq[i])
        t_prev = int(t_seq[i + 1])
        if t_cur == 0:
            break

        t_in = torch.tensor([t_cur], dtype=torch.long, device=DEVICE)

        # Classifier-free guidance
        eps_u = model(x, t_in, null)
        eps_c = model(x, t_in, c)
        eps   = eps_u + guidance_w * (eps_c - eps_u)

        # DDIM update
        a_t    = float(alphas_bar[t_cur])
        a_prev = float(alphas_bar[max(t_prev, 0)])
        x0_hat = (x - math.sqrt(1.0 - a_t) * eps) / math.sqrt(a_t)
        x      = math.sqrt(a_prev) * x0_hat + math.sqrt(1.0 - a_prev) * eps

    return x.squeeze(0).cpu().numpy()   # (4, 80) float32


def generate_synthetic(model, X_U_norm, alphas_bar, mu, sigma,
                       guidance_w=GUIDANCE_W):
    """
    For each Pool U window (normalized), generate one synthetic sample per
    class (0 and 1). Outputs are denormalized before computing features and
    preservation scores so that all values are in original signal units.

    Returns a DataFrame with columns:
        ch610_mean, ch705_mean, ch810_mean, ch940_mean,
        class_label, preservation_score
    """
    print(f"\n  Generating synthetic samples (guidance_w={guidance_w}) …")
    records    = []
    flagged    = 0
    rng_gen    = np.random.default_rng(7)

    for i, x_u_norm in enumerate(X_U_norm):
        # x_u_norm: (80, 4) float32 — already normalized
        a_start  = float(alphas_bar[T_U_MAX])
        eps_init = rng_gen.standard_normal(x_u_norm.shape).astype(np.float32)
        x_noised = (math.sqrt(a_start) * x_u_norm
                    + math.sqrt(1.0 - a_start) * eps_init)   # (80, 4)

        # (4, 80) tensor for model
        x_t_torch = torch.tensor(x_noised.T, dtype=torch.float32)

        # Denormalize the Pool U window → raw units for preservation reference
        x_u_raw   = x_u_norm * sigma[None, :] + mu[None, :]  # (80, 4)
        orig_feat  = x_u_raw.mean(axis=0)   # (4,) in raw signal units

        for c in [0, 1]:
            x_gen_norm = ddim_sample(model, x_t_torch, T_U_MAX, c,
                                     alphas_bar, guidance_w=guidance_w)  # (4,80)
            # Denormalize: (4, 80) → (80, 4) → raw units
            x_gen_T    = x_gen_norm.T                              # (80, 4)
            x_gen_raw  = x_gen_T * sigma[None, :] + mu[None, :]   # (80, 4)
            gen_feat   = x_gen_raw.mean(axis=0)                    # (4,) raw units

            norm_orig = np.linalg.norm(orig_feat) + 1e-8
            pres      = float(np.linalg.norm(gen_feat - orig_feat) / norm_orig)

            if pres >= PRESERVE_THRESH_SOFT:
                flagged += 1

            records.append({
                "ch610_mean":        float(gen_feat[0]),
                "ch705_mean":        float(gen_feat[1]),
                "ch810_mean":        float(gen_feat[2]),
                "ch940_mean":        float(gen_feat[3]),
                "class_label":       c,
                "preservation_score": pres,
            })

        if (i + 1) % 30 == 0 or (i + 1) == len(X_U):
            print(f"    {i + 1}/{len(X_U)} windows processed …")

    syn_df = pd.DataFrame(records)
    n_syn  = len(syn_df)
    n_c0   = int((syn_df["class_label"] == 0).sum())
    n_c1   = int((syn_df["class_label"] == 1).sum())
    n_pass = int((syn_df["preservation_score"] < PRESERVE_THRESH_SOFT).sum())

    print(f"\n  Total synthetic samples generated : {n_syn}")
    print(f"  Class 0 (Stable)                  : {n_c0}")
    print(f"  Class 1 (Changing)                : {n_c1}")
    print(f"  Passing preservation filter (<{PRESERVE_THRESH_SOFT}) : {n_pass}")
    print(f"  Flagged (score ≥ {PRESERVE_THRESH_SOFT}, kept)        : {flagged}")

    return syn_df


# ═════════════════════════════════════════════════════════════════════════════
# PART 6 — DOWNSTREAM EVALUATION (LOO logistic regression ablation)
# ═════════════════════════════════════════════════════════════════════════════

def _loo_eval(X_real, Y_real, X_aug=None, y_aug=None, label=""):
    """LOO accuracy + sensitivity + specificity. Test always on X_real only."""
    loo    = LeaveOneOut()
    y_pred = np.zeros(len(X_real), dtype=int)

    for train_idx, test_idx in loo.split(X_real):
        Xtr, ytr = X_real[train_idx], Y_real[train_idx]
        if X_aug is not None and len(X_aug) > 0:
            Xtr = np.vstack([Xtr, X_aug])
            ytr = np.concatenate([ytr, y_aug])
        clf = LogisticRegression(max_iter=2000, random_state=42,
                                 solver="lbfgs")
        # Skip fold if only one class present
        if len(np.unique(ytr)) < 2:
            y_pred[test_idx] = ytr[0] if len(ytr) > 0 else 0
            continue
        clf.fit(Xtr, ytr)
        y_pred[test_idx] = clf.predict(X_real[test_idx])

    acc  = accuracy_score(Y_real, y_pred)
    cm   = confusion_matrix(Y_real, y_pred, labels=[0, 1])
    # Handle edge case of single-class ground truth
    tn = fp = fn = tp = 0
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")

    print(f"  {label:<45s}  acc={acc:.3f}  sens={sens:.3f}  spec={spec:.3f}")
    return {"condition": label, "accuracy": acc, "sensitivity": sens,
            "specificity": spec}


def evaluate(X_L, Y_L, syn_df_main, model, X_U_norm, alphas_bar, mu, sigma):
    print("\n" + "=" * 65)
    print("PART 6 — Downstream evaluation (LOO logistic regression)")
    print("=" * 65)

    # Real features: mean of each channel over window time axis
    X_real = X_L.mean(axis=1).astype(np.float64)   # (N_L, 4)
    Y_real = Y_L.astype(int)

    feat_cols = ["ch610_mean", "ch705_mean", "ch810_mean", "ch940_mean"]

    # Condition A — real only
    res_A = _loo_eval(X_real, Y_real, label="A — Real only (baseline)")

    # Condition B — real + all synthetic
    X_B = syn_df_main[feat_cols].values
    y_B = syn_df_main["class_label"].values.astype(int)
    res_B = _loo_eval(X_real, Y_real, X_B, y_B,
                      label="B — Real + synthetic (all)")

    # Condition C — real + preservation-filtered synthetic (score < 0.3)
    mask_C = syn_df_main["preservation_score"] < PRESERVE_THRESH_HARD
    X_C = syn_df_main.loc[mask_C, feat_cols].values
    y_C = syn_df_main.loc[mask_C, "class_label"].values.astype(int)
    res_C = _loo_eval(X_real, Y_real, X_C, y_C,
                      label=f"C — Real + synthetic (pres < {PRESERVE_THRESH_HARD})")

    # Condition D — real + synthetic regenerated with higher guidance (w=2.0)
    print(f"\n  Regenerating with guidance_w={GUIDANCE_W_D} for Condition D …")
    syn_df_D = generate_synthetic(model, X_U_norm, alphas_bar, mu, sigma,
                                  guidance_w=GUIDANCE_W_D)
    X_D = syn_df_D[feat_cols].values
    y_D = syn_df_D["class_label"].values.astype(int)
    res_D = _loo_eval(X_real, Y_real, X_D, y_D,
                      label=f"D — Real + synthetic (guidance w={GUIDANCE_W_D})")

    results = pd.DataFrame([res_A, res_B, res_C, res_D])
    csv_path = os.path.join(OUTPUT_DIR, "step1_ablation_results.csv")
    results.to_csv(csv_path, index=False)
    print(f"\n  Saved → {csv_path}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(11, 6))
    conds   = ["A", "B", "C", "D"]
    metrics = {"Accuracy": "accuracy", "Sensitivity": "sensitivity",
               "Specificity": "specificity"}
    x    = np.arange(len(conds))
    bw   = 0.25
    cols = ["steelblue", "darkorange", "green"]

    for j, (name, col_key) in enumerate(metrics.items()):
        vals = [r[col_key] for r in [res_A, res_B, res_C, res_D]]
        # Replace NaN with 0 for plotting
        vals = [v if not math.isnan(v) else 0.0 for v in vals]
        ax.bar(x + j * bw, vals, bw, label=name, color=cols[j], alpha=0.85)

    ax.set_xticks(x + bw)
    ax.set_xticklabels([
        "A\n(Real only)",
        "B\n(+All syn)",
        f"C\n(+Pres<{PRESERVE_THRESH_HARD})",
        f"D\n(+w={GUIDANCE_W_D})"
    ])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Step 1 — Ablation: Synthetic Augmentation Effect on LOO Accuracy")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "figure2b_ablation_accuracy.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved → {os.path.join(OUTPUT_DIR, 'figure2b_ablation_accuracy.png')}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# PART 7 — VISUALIZATION
# ═════════════════════════════════════════════════════════════════════════════

def visualize(X_L, Y_L, X_U, syn_df):
    print("\n" + "=" * 65)
    print("PART 7 — Visualization")
    print("=" * 65)
    feat_cols = ["ch610_mean", "ch705_mean", "ch810_mean", "ch940_mean"]

    # ── Figure 2c: PCA of real vs synthetic ───────────────────────────────────
    X_L_feat  = X_L.mean(axis=1)                         # (N_L, 4)
    X_U_feat  = X_U.mean(axis=1)                         # (N_U, 4)
    X_syn     = syn_df[feat_cols].values                 # (N_syn, 4)
    syn_label = syn_df["class_label"].values

    all_feat  = np.vstack([X_L_feat, X_U_feat, X_syn]).astype(np.float64)
    pca       = PCA(n_components=2, random_state=42)
    all_pca   = pca.fit_transform(all_feat)
    ev        = pca.explained_variance_ratio_ * 100

    nL, nU = len(X_L_feat), len(X_U_feat)
    L_pca  = all_pca[:nL]
    U_pca  = all_pca[nL:nL + nU]
    S_pca  = all_pca[nL + nU:]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(L_pca[:, 0], L_pca[:, 1], color="steelblue",
               marker="o", alpha=0.7, s=60, label="Real Pool L (clean)", zorder=3)
    ax.scatter(U_pca[:, 0], U_pca[:, 1], color="darkorange",
               marker=".", alpha=0.4, s=30, label="Real Pool U (messy)", zorder=2)
    mask0 = syn_label == 0
    mask1 = syn_label == 1
    ax.scatter(S_pca[mask0, 0], S_pca[mask0, 1], color="green",
               marker="o", alpha=0.5, s=30, label="Synthetic class 0 (Stable)", zorder=4)
    ax.scatter(S_pca[mask1, 0], S_pca[mask1, 1], color="red",
               marker="o", alpha=0.5, s=30, label="Synthetic class 1 (Changing)", zorder=4)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% var)")
    ax.set_title("Synthetic Samples vs Real Distributions")
    ax.legend(fontsize=8)
    plt.tight_layout()
    p2c = os.path.join(OUTPUT_DIR, "figure2c_synthetic_pca.png")
    fig.savefig(p2c, dpi=150)
    plt.close(fig)
    print(f"  Saved → {p2c}")

    # ── Figure 2d: Preservation score distribution ────────────────────────────
    scores = syn_df["preservation_score"].values
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(scores, bins=40, color="steelblue", alpha=0.8, edgecolor="white")
    ax.axvline(PRESERVE_THRESH_HARD, color="red",    linestyle="--", lw=1.8,
               label=f"Hard threshold = {PRESERVE_THRESH_HARD}")
    ax.axvline(PRESERVE_THRESH_SOFT, color="orange", linestyle="--", lw=1.8,
               label=f"Soft threshold = {PRESERVE_THRESH_SOFT}")
    pct_hard = 100.0 * (scores < PRESERVE_THRESH_HARD).mean()
    pct_soft = 100.0 * (scores < PRESERVE_THRESH_SOFT).mean()
    ax.set_xlabel("Preservation score  (‖gen_feat − orig_feat‖ / ‖orig_feat‖)")
    ax.set_ylabel("Count")
    ax.set_title(
        f"Step 1 — Preservation Score Distribution  "
        f"({pct_hard:.1f}% < {PRESERVE_THRESH_HARD},  "
        f"{pct_soft:.1f}% < {PRESERVE_THRESH_SOFT})"
    )
    ax.legend()
    plt.tight_layout()
    p2d = os.path.join(OUTPUT_DIR, "figure2d_preservation_scores.png")
    fig.savefig(p2d, dpi=150)
    plt.close(fig)
    print(f"  Saved → {p2d}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "╔" + "═" * 63 + "╗")
    print("║" + " STEP 1 — Semi-supervised Diffusion Model".center(63) + "║")
    print("╚" + "═" * 63 + "╝")
    print(
        "\nPlease ensure labels.csv exists in the project root with "
        "columns:\n    filename, class_label  (0=Stable, 1=Changing)\n"
    )

    # ── Build noise schedule ──────────────────────────────────────────────────
    alphas_bar = build_alphas_bar(T, S_COSINE)   # (T+1,) numpy float32
    print(f"  Noise schedule: cosine  T={T}  s={S_COSINE}")
    print(f"  alpha_bar[0]={alphas_bar[0]:.4f}  "
          f"alpha_bar[{T_L_MAX}]={alphas_bar[T_L_MAX]:.4f}  "
          f"alpha_bar[{T_U_MAX}]={alphas_bar[T_U_MAX]:.4f}  "
          f"alpha_bar[{T}]={alphas_bar[T]:.4f}")

    # ── Load data ─────────────────────────────────────────────────────────────
    X_L, Y_L, X_U = load_all_data()

    # ── Normalization (Pool L stats, applied to both pools) ───────────────────
    print("\n" + "=" * 65)
    print("PART 1b — Normalization")
    print("=" * 65)
    mu, sigma = compute_normalization_stats(X_L)

    stats_path = os.path.join(OUTPUT_DIR, "normalization_stats.npz")
    np.savez(stats_path, mu=mu, sigma=sigma,
             channel_names=np.array(KEY_CHANNELS))
    print(f"  Stats saved → {stats_path}")

    X_L_norm = normalize(X_L, mu, sigma)
    X_U_norm = normalize(X_U, mu, sigma)

    # Verify: Pool L ch940 should be ≈ mean=0, std=1
    ch940_L = X_L_norm[:, :, 3].ravel()
    ch940_U = X_U_norm[:, :, 3].ravel()
    print(f"  Pool L normalized: ch940 mean={ch940_L.mean():.4f} "
          f"std={ch940_L.std():.4f}")
    print(f"  Pool U normalized: ch940 mean={ch940_U.mean():.4f} "
          f"std={ch940_U.std():.4f}  "
          f"(shifted — expected, domain gap preserved)")

    # ── Train ─────────────────────────────────────────────────────────────────
    model = train(X_L_norm, Y_L, X_U_norm, alphas_bar)

    # ── Generate synthetic samples ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("PART 5 — DDIM inference + synthetic generation")
    print("=" * 65)

    syn_df = generate_synthetic(model, X_U_norm, alphas_bar, mu, sigma,
                                guidance_w=GUIDANCE_W)
    syn_path = os.path.join(OUTPUT_DIR, "synthetic_labeled.csv")
    syn_df.to_csv(syn_path, index=False)
    print(f"\n  Synthetic dataset saved → {syn_path}")

    # ── Downstream evaluation (raw X_L for feature extraction) ───────────────
    ablation_df = evaluate(X_L, Y_L, syn_df, model, X_U_norm, alphas_bar,
                           mu, sigma)

    # ── Visualization (raw X_L / X_U for feature extraction) ─────────────────
    visualize(X_L, Y_L, X_U, syn_df)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("STEP 1 COMPLETE SUMMARY")
    print("=" * 65)
    print(f"  Synthetic samples : {len(syn_df)}")
    print(f"  Best model        : {os.path.join(OUTPUT_DIR, 'diffusion_model_best.pt')}")
    print(f"  Final model       : {os.path.join(OUTPUT_DIR, 'diffusion_model_final.pt')}")
    print(f"\n  Ablation results:")
    print(ablation_df.to_string(index=False, float_format="{:.3f}".format))
    print(f"\n  Output files in {OUTPUT_DIR}/:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        print(f"    {f}")
    print()


if __name__ == "__main__":
    main()
