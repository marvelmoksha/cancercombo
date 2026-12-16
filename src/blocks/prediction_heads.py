import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig
from typing import Tuple

class CancerComboBlock(nn.Module):
    """CancerCombo MLP Block with Linear, LayerNorm, ReLU, and Dropout."""
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(int(in_channels), int(out_channels)),
            nn.LayerNorm((int(out_channels),), eps=1e-05, elementwise_affine=True),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CancerComboPredictionHead(nn.Module):
    """CancerCombo 3-block progressively shrinking MLP Prediction Head for biophysical parameters."""
    def __init__(self, in_channels: int = 512, emb_size: int = 256, dropout: float = 0.2):
        super().__init__()
        emb_size = int(emb_size)
        if emb_size < 4 or emb_size % 4 != 0:
            raise ValueError(f"emb_size must be >= 4 and divisible by 4, got {emb_size}")
        layers = [
            CancerComboBlock(in_channels, emb_size, dropout=dropout),
            CancerComboBlock(emb_size, emb_size // 2, dropout=dropout),
            CancerComboBlock(emb_size // 2, emb_size // 4, dropout=dropout),
            nn.Linear(emb_size // 4, 1)
        ]
        self.prediction_head = nn.Sequential(*layers)

        for name, param in self.prediction_head.named_parameters():
            if 'weight' in name and len(param.data.shape) > 1:
                nn.init.kaiming_normal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.prediction_head(input)


class CancerComboPredictionHeads(nn.Module):
    """CancerCombo parameter prediction heads for Bivariate Hill parameters."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        in_channels = getattr(config, "d_model", 256) * 2  # Unified representation dim (256 * 2 = 512)
        emb_size = getattr(config, "prediction_head_emb_size", 256)
        dropout = getattr(config, "dropout", 0.2)
        
        # Validate parameter bounds exist and lower < upper
        if not hasattr(config, "e_min") or not hasattr(config, "e_max"):
            raise ValueError("Configuration missing required 'e_min' or 'e_max' bounds.")
        try:
            e_min_val = float(config.e_min)
            e_max_val = float(config.e_max)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"e_min and e_max must be finite floats; got e_min={config.e_min}, e_max={config.e_max}") from exc
        if e_min_val != e_min_val or e_min_val in (float("inf"), float("-inf")):
            raise ValueError(f"e_min must be finite; got e_min={config.e_min}")
        if e_max_val != e_max_val or e_max_val in (float("inf"), float("-inf")):
            raise ValueError(f"e_max must be finite; got e_max={config.e_max}")
        if e_min_val < 0.0:
            raise ValueError(f"e_min must be non-negative (>= 0.0); got e_min={config.e_min}")
        if e_min_val >= e_max_val:
            raise ValueError(f"e_min must be strictly less than e_max; got e_min={config.e_min}, e_max={config.e_max}")
        self.e_min = e_min_val
        self.e_max = e_max_val

        if not hasattr(config, "c_min") or not hasattr(config, "c_max"):
            raise ValueError("Configuration missing required 'c_min' or 'c_max' bounds.")
        if float(config.c_min) <= 0 or float(config.c_max) <= 0:
            raise ValueError(f"Concentration bounds must be positive; got c_min={config.c_min}, c_max={config.c_max}")
        if float(config.c_min) >= float(config.c_max):
            raise ValueError(f"c_min must be strictly less than c_max; got c_min={config.c_min}, c_max={config.c_max}")

        # Calculate log-space boundaries for C1 and C2
        c_min_safe = max(float(config.c_min), 1e-12)
        c_max_safe = max(float(config.c_max), 1e-12)
        self.log_c_min = math.log(c_min_safe)
        self.log_c_max = math.log(c_max_safe)
        if self.log_c_min >= self.log_c_max:
            raise ValueError(f"log_c_min must be strictly less than log_c_max; got log_c_min={self.log_c_min}, log_c_max={self.log_c_max}")

        if not hasattr(config, "h_min") or not hasattr(config, "h_max"):
            raise ValueError("Configuration missing required 'h_min' or 'h_max' bounds.")
        if float(config.h_min) >= float(config.h_max):
            raise ValueError(f"h_min must be strictly less than h_max; got h_min={config.h_min}, h_max={config.h_max}")

        if not hasattr(config, "alpha_min") or not hasattr(config, "alpha_max"):
            raise ValueError("Configuration missing required 'alpha_min' or 'alpha_max' bounds.")
        if float(config.alpha_min) >= float(config.alpha_max):
            raise ValueError(f"alpha_min must be strictly less than alpha_max; got alpha_min={config.alpha_min}, alpha_max={config.alpha_max}")

        # 8 CancerCombo Prediction Heads for Bivariate Hill parameters
        self.head_e1 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_e2 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_e3 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_log_c1 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_log_c2 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_h1 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_h2 = CancerComboPredictionHead(in_channels, emb_size, dropout)
        self.head_alpha = CancerComboPredictionHead(in_channels, emb_size, dropout)

        # Initialize final prediction layer of alpha head so bounded alpha initially equals 1.0.
        # alpha = 1.0 is the chosen initial reference value for the model's alpha parameter.
        # Its biological interpretation depends on the mathematical formulation and the reference model used.
        alpha_min = float(self.config.alpha_min)
        alpha_max = float(self.config.alpha_max)

        if not alpha_min < 1.0 < alpha_max:
            raise ValueError(
                "Alpha initialization to 1.0 requires "
                "alpha_min < 1.0 < alpha_max; "
                f"got alpha_min={alpha_min}, "
                f"alpha_max={alpha_max}"
            )

        last = self.head_alpha.prediction_head[-1]

        target = (
            (1.0 - alpha_min)
            / (alpha_max - alpha_min)
        )

        nn.init.constant_(
            last.bias,
            math.log(target / (1.0 - target)),
        )

        nn.init.zeros_(last.weight)

    def forward(
        self,
        unified_rep: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predicts e1, e2, e3, log_c1, log_c2, h1, h2, and alpha parameters over unified representation.

        Args:
            unified_rep: Unified drug combination feature tensor of shape (B, 512).

        Returns:
            Tuple[torch.Tensor, ...]: Constrained scalars of shape (B, 1) each.
        """
        raw_e1 = self.head_e1(unified_rep)
        raw_e2 = self.head_e2(unified_rep)
        raw_e3 = self.head_e3(unified_rep)
        raw_log_c1 = self.head_log_c1(unified_rep)
        raw_log_c2 = self.head_log_c2(unified_rep)
        raw_h1 = self.head_h1(unified_rep)
        raw_h2 = self.head_h2(unified_rep)
        raw_alpha = self.head_alpha(unified_rep)

        def squash(raw, lo, hi):
            return lo + (hi - lo) * torch.sigmoid(raw)

        # Configurable bounded efficacy transformations: e in (e_min, e_max) relative to e0
        e1 = squash(raw_e1, self.e_min, self.e_max)
        e2 = squash(raw_e2, self.e_min, self.e_max)
        e3 = squash(raw_e3, self.e_min, self.e_max)

        log_c1 = squash(
            raw_log_c1,
            self.log_c_min,
            self.log_c_max,
        )

        log_c2 = squash(
            raw_log_c2,
            self.log_c_min,
            self.log_c_max,
        )

        h1 = squash(
            raw_h1,
            self.config.h_min,
            self.config.h_max,
        )

        h2 = squash(
            raw_h2,
            self.config.h_min,
            self.config.h_max,
        )

        alpha = squash(
            raw_alpha,
            self.config.alpha_min,
            self.config.alpha_max,
        )

        return e1, e2, e3, log_c1, log_c2, h1, h2, alpha
