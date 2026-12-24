"""
Models and loss functions for WOLO 2.0 (audited & hardened):
  - WoloCNN (faithful 17.07M original 3-block VGG + Flatten -> Dense(512))
  - WoloCNNGAP (0.29M 3-block conv trunk + GlobalAveragePooling2D)
  - Modern timm backbones with exact pretrained normalization stats (fixes ViT IN21k 0.5/0.5 mean/std!)
  - Losses: log_huber (default), log_mse, linear_mse, mape (no dead grads), hl_gauss (K=64), ce_5class (human study only)
"""
import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

HLG_MIN_LOG10 = -1.0   # 0.1 mg
HLG_MAX_LOG10 = 2.0    # 100.0 mg
HLG_NUM_BINS = 64


class WoloCNN(nn.Module):
    """Faithful PyTorch implementation of Fabian's original 3-block VGG-style CNN (17.07M params)."""
    def __init__(self, out_dim: int = 1, use_gap: bool = False):
        super().__init__()
        self.use_gap = use_gap
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25) if use_gap else nn.Dropout(0.25),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25) if use_gap else nn.Dropout(0.25),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25) if use_gap else nn.Dropout(0.25),
        )
        if use_gap:
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, out_dim),
            )
        else:
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 16 * 16, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(512, out_dim),
            )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x)


BACKBONE_REGISTRY = {
    "wolo_cnn":             ("custom_flat", None),
    "wolo_cnn_gap":         ("custom_gap", None),
    "resnet18":             ("timm", "resnet18.a1_in1k"),
    "efficientnet_b0":      ("timm", "efficientnet_b0.ra_in1k"),
    "convnext_tiny_in22k":  ("timm", "convnext_tiny.fb_in22k_ft_in1k"),
    "convnext_tiny_dinov3": ("timm", "convnext_tiny.dinov3_lvd1689m"),
    "vit_small_in21k":      ("timm", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
    "vit_small_dinov3":     ("timm", "vit_small_patch16_dinov3.lvd1689m"),
}


def build_model(backbone: str, loss_type: str, img_size: int = 128, drop_path_rate: float = 0.1) -> Tuple[nn.Module, Tuple[float, float, float], Tuple[float, float, float]]:
    """Returns (model, norm_mean, norm_std) using exact pretrained_cfg statistics for every timm model."""
    if loss_type == "hl_gauss":
        out_dim = HLG_NUM_BINS
    elif loss_type == "ce_5class":
        out_dim = 5
    else:
        out_dim = 1

    kind, timm_name = BACKBONE_REGISTRY[backbone]
    if kind == "custom_flat":
        assert img_size == 128, "WoloCNN expects 128x128 input"
        return WoloCNN(out_dim=out_dim, use_gap=False), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    if kind == "custom_gap":
        return WoloCNN(out_dim=out_dim, use_gap=True), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    import timm  # Lazy import so Windows DataLoader workers never import timm!
    kwargs = {"pretrained": True, "num_classes": out_dim}
    if "vit_" in timm_name:
        kwargs["img_size"] = img_size
        kwargs["drop_path_rate"] = drop_path_rate
    elif "convnext" in timm_name:
        kwargs["drop_path_rate"] = drop_path_rate
    model = timm.create_model(timm_name, **kwargs)
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    mean = tuple(float(v) for v in cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in cfg.get("std", (0.229, 0.224, 0.225)))
    return model, mean, std


class HLGaussLoss(nn.Module):
    """Histogram Loss with Gaussian target smoothing (Imani & White 2018) on log10(mass_mg)."""
    def __init__(self, min_val=HLG_MIN_LOG10, max_val=HLG_MAX_LOG10, num_bins=HLG_NUM_BINS, sigma_ratio=0.75):
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        edges = torch.linspace(self.min_val, self.max_val, num_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = (self.max_val - self.min_val) / num_bins
        self.sigma = float(sigma_ratio * bin_width)
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)

    def target_probs(self, z_true: torch.Tensor) -> torch.Tensor:
        # Zero GPU->CPU syncs (uses Python floats self.min_val/self.max_val)
        z = z_true.clamp(self.min_val, self.max_val).unsqueeze(1)
        denom = self.sigma * math.sqrt(2.0)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.unsqueeze(0) - z) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
        probs = probs / probs.sum(dim=1, keepdim=True)
        return probs

    def forward(self, logits: torch.Tensor, z_true: torch.Tensor) -> torch.Tensor:
        target = self.target_probs(z_true)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target * log_probs).sum(dim=-1).mean()

    @torch.no_grad()
    def decode_log10(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.centers.unsqueeze(0)).sum(dim=-1)


class WoloLoss(nn.Module):
    """Unified loss & decoding wrapper for WOLO 2.0 regression & 5-class human benchmark."""
    def __init__(self, loss_type: str):
        super().__init__()
        self.loss_type = loss_type
        self.hlg = HLGaussLoss() if loss_type == "hl_gauss" else None

    def forward(self, out: torch.Tensor, mass_mg: torch.Tensor, class5: torch.Tensor = None) -> torch.Tensor:
        out_f = out.float()
        mass_f = mass_mg.float().clamp_min(0.05)
        z_true = torch.log10(mass_f)

        if self.loss_type == "log_huber":
            pred_z = out_f.squeeze(-1)
            return F.smooth_l1_loss(pred_z, z_true, beta=0.05)
        elif self.loss_type == "log_mse":
            pred_z = out_f.squeeze(-1)
            return F.mse_loss(pred_z, z_true)
        elif self.loss_type == "linear_mse":
            pred_mg = F.softplus(out_f.squeeze(-1)) + 1e-3
            return F.mse_loss(pred_mg, mass_f)
        elif self.loss_type == "mape":
            raw = out_f.squeeze(-1)
            pred_z = raw.clamp(-1.3, 2.3)
            pred_mg = torch.pow(10.0, pred_z)
            # Soft out-of-bounds penalty prevents dead gradients if raw leaves [-1.3, 2.3]
            oob_pen = (raw - pred_z).abs().mean()
            return torch.mean(torch.abs(pred_mg - mass_f) / mass_f) + oob_pen
        elif self.loss_type == "hl_gauss":
            return self.hlg(out_f, z_true)
        elif self.loss_type == "ce_5class":
            return F.cross_entropy(out_f, class5.long())
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    @torch.no_grad()
    def predict_mass_mg(self, out: torch.Tensor) -> torch.Tensor:
        out_f = out.float()
        if self.loss_type in ("log_huber", "log_mse", "mape"):
            pred_z = out_f.squeeze(-1).clamp(-1.3, 2.3)
            return torch.pow(10.0, pred_z)
        elif self.loss_type == "linear_mse":
            return (F.softplus(out_f.squeeze(-1)) + 1e-3).clamp(0.05, 200.0)
        elif self.loss_type == "hl_gauss":
            pred_z = self.hlg.decode_log10(out_f)
            return torch.pow(10.0, pred_z)
        elif self.loss_type == "ce_5class":
            centers = torch.tensor([1.3, 3.0, 6.8, 15.4, 35.1], device=out_f.device, dtype=torch.float32)
            return centers[out_f.argmax(dim=-1)]
        else:
            raise ValueError(self.loss_type)
