"""
WOLO 2.0 Zero-Copy Streaming Dataset & Physically Principled Augmentation Pipeline.
Streams directly from uncompressed ZIP_STORED archives on NVMe using precomputed byte offsets.
Returns uint8 CHW tensors for 4x smaller Windows IPC and exact per-backbone GPU normalization.
"""
import math
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
DS_ROOT = ROOT / "DATASETS"

ARCHIVE_PATHS = {
    "mca_train": DS_ROOT / "MultiCamAnts" / "train.zip",
    "mca_test": DS_ROOT / "MultiCamAnts" / "test.zip",
    "synth_simple": DS_ROOT / "synth-simple.zip",
    "synth_standard": DS_ROOT / "synth-standard.zip",
    "test_a": DS_ROOT / "Benchmarks" / "TEST_A.zip",
    "test_b": DS_ROOT / "Benchmarks" / "TEST_B.zip",
}
ARCHIVE_NAMES = list(ARCHIVE_PATHS.keys())
ARCHIVE_TO_ID = {k: i for i, k in enumerate(ARCHIVE_NAMES)}


def _anti_alias_preblur(img: np.ndarray, scale: float) -> np.ndarray:
    """cv2.warpAffine ignores INTER_AREA; apply principled Gaussian pre-blur when downscaling."""
    if scale < 0.999:
        sigma = 0.5 * math.sqrt(max(1.0 / (scale * scale) - 1.0, 0.0))
        if sigma > 0.15:
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)
    return img


def apply_isotropic_scale(img: np.ndarray, scale: float) -> np.ndarray:
    """Apply strictly isotropic (aspect-ratio preserving) scale around image center for scale-response diagnostics."""
    if abs(scale - 1.0) < 1e-6:
        return img
    h, w = img.shape[:2]
    img = _anti_alias_preblur(img, scale)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, scale)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def apply_augmentation(img: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Clean, bug-free augmentation suite (fixes TF2 RandomBrightness 0..255 bug & anisotropic RandomZoom):
      - none:         no augmentation
      - standard:     random H/V flip + random 360-deg rotation + mild translation + mild brightness/contrast
      - photo_gray:   standard + stronger WB/gamma/photometric jitter + random grayscale (p=0.15) + mild blur
      - scale_mild:   photo_gray + isotropic log-uniform scale [0.9, 1.1]
      - scale_strong: photo_gray + isotropic log-uniform scale [0.5, 2.0] (forces scale-invariant allometric cues!)
    """
    if mode == "none":
        return img

    h, w = img.shape[:2]

    # 1. Random flips (ants have arbitrary walking direction)
    if rng.random() < 0.5:
        img = img[:, ::-1]
    if rng.random() < 0.5:
        img = img[::-1, :]

    # 2. Combined rotation (0..360 deg) + optional strictly isotropic scale (sx == sy) in a SINGLE warpAffine
    angle = float(rng.uniform(0.0, 360.0))
    if mode == "scale_mild":
        scale = float(np.exp(rng.uniform(math.log(0.9), math.log(1.1))))
    elif mode == "scale_strong":
        scale = float(np.exp(rng.uniform(math.log(0.5), math.log(2.0))))
    else:
        scale = 1.0

    # Mild translation jitter (+-6 px) to prevent center-only shortcut
    tx = float(rng.uniform(-6.0, 6.0))
    ty = float(rng.uniform(-6.0, 6.0))

    img = _anti_alias_preblur(img, scale)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 3. Photometric jitter (properly scaled in [0, 1] float!)
    img_f = img.astype(np.float32) * (1.0 / 255.0)
    if mode == "standard":
        alpha = float(rng.uniform(0.85, 1.15))
        beta = float(rng.uniform(-0.10, 0.10))
        img_f = np.clip(img_f * alpha + beta, 0.0, 1.0)
    else:
        ch_gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
        alpha = float(rng.uniform(0.75, 1.30))
        beta = float(rng.uniform(-0.15, 0.20))
        img_f = np.clip(img_f * ch_gain * alpha + beta, 0.0, 1.0)
        if rng.random() < 0.30:
            gamma = float(rng.uniform(0.75, 1.35))
            img_f = np.power(img_f.clip(1e-6, 1.0), gamma)
        if rng.random() < 0.15:
            gray = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
            img_f = np.stack([gray, gray, gray], axis=-1)
        if rng.random() < 0.20:
            k = int(rng.choice([3, 5]))
            img_f = cv2.GaussianBlur(img_f, (k, k), sigmaX=float(rng.uniform(0.4, 1.2)))

    return np.clip(img_f * 255.0, 0.0, 255.0).astype(np.uint8)


class ZeroCopyZipDataset(Dataset):
    """Streams images directly from ZIP_STORED byte offsets using per-worker file handles.
    Returns uint8 CHW tensors (4x less IPC) so train.py can apply exact per-backbone GPU normalization."""
    def __init__(
        self,
        df: pd.DataFrame,
        img_size: int = 128,
        aug_mode: str = "none",
        eval_scale: float = 1.0,
    ):
        self.archive_ids = df["archive"].astype(str).map(ARCHIVE_TO_ID).to_numpy(dtype=np.int8)
        self.offsets = df["offset"].to_numpy(dtype=np.int64)
        self.sizes = df["size"].to_numpy(dtype=np.int32)
        self.mass_mg = df["mass_mg"].to_numpy(dtype=np.float32)
        self.class5 = df["class5"].to_numpy(dtype=np.int8)
        self.class20 = df["class20"].to_numpy(dtype=np.int8)
        self.img_size = int(img_size)
        self.aug_mode = aug_mode
        self.eval_scale = float(eval_scale)
        self._handles = None
        self._rng = None

    def _ensure_handles(self):
        if self._handles is None:
            cv2.setNumThreads(0)
            self._handles = [open(ARCHIVE_PATHS[k], "rb") for k in ARCHIVE_NAMES]
            # Strictly deterministic per-worker seed derived from PyTorch worker seed (no os.getpid)
            seed = int(torch.initial_seed() % (2**32))
            self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx: int):
        self._ensure_handles()
        aid = int(self.archive_ids[idx])
        fh = self._handles[aid]
        fh.seek(int(self.offsets[idx]))
        buf = fh.read(int(self.sizes[idx]))
        arr = np.frombuffer(buf, dtype=np.uint8)
        # Always decode as 3-channel BGR (handles 1-channel grayscale Test-A automatically)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"cv2.imdecode failed for idx={idx} archive={ARCHIVE_NAMES[aid]} offset={self.offsets[idx]}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.eval_scale != 1.0:
            img = apply_isotropic_scale(img, self.eval_scale)

        if self.aug_mode != "none":
            img = apply_augmentation(img, self.aug_mode, self._rng)

        if self.img_size != img.shape[0] or self.img_size != img.shape[1]:
            interp = cv2.INTER_AREA if self.img_size < img.shape[0] else cv2.INTER_LINEAR
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=interp)

        # Return contiguous uint8 CHW tensor (4x smaller Windows IPC)
        x = np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.uint8)
        return (
            torch.from_numpy(x),
            torch.tensor(self.mass_mg[idx], dtype=torch.float32),
            torch.tensor(self.class5[idx], dtype=torch.long),
        )

    def __del__(self):
        if self._handles is not None:
            for fh in self._handles:
                try:
                    fh.close()
                except Exception:
                    pass


class BalancedGroupEpochSampler(Sampler[int]):
    """Samples N_samples per epoch uniformly across groups (e.g., (ant_id, camera) for real data,
    and optionally mixes synthetic data at a controlled ratio with matched gradient steps)."""
    def __init__(
        self,
        real_groups: List[np.ndarray],
        n_real_per_epoch: int,
        synth_groups: Optional[List[np.ndarray]] = None,
        n_synth_per_epoch: int = 0,
        seed: int = 42,
    ):
        self.real_groups = [g for g in real_groups if len(g) > 0]
        self.n_real = int(n_real_per_epoch)
        self.synth_groups = [g for g in (synth_groups or []) if len(g) > 0]
        self.n_synth = int(n_synth_per_epoch) if self.synth_groups else 0
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n_real + self.n_synth

    def _sample_from_groups(self, groups: List[np.ndarray], total: int, rng: np.random.Generator) -> np.ndarray:
        if total <= 0 or not groups:
            return np.empty(0, dtype=np.int64)
        n_g = len(groups)
        per_g = total // n_g
        rem = total % n_g
        order = rng.permutation(n_g)
        chunks = []
        for rank, gi in enumerate(order):
            k = per_g + (1 if rank < rem else 0)
            pool = groups[gi]
            if k <= len(pool):
                chosen = rng.choice(pool, size=k, replace=False)
            else:
                chosen = rng.choice(pool, size=k, replace=True)
            chunks.append(chosen)
        return np.concatenate(chunks)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 10007)
        real_idx = self._sample_from_groups(self.real_groups, self.n_real, rng)
        synth_idx = self._sample_from_groups(self.synth_groups, self.n_synth, rng)
        combined = np.concatenate([real_idx, synth_idx]) if len(synth_idx) else real_idx
        rng.shuffle(combined)
        return iter(combined.tolist())
