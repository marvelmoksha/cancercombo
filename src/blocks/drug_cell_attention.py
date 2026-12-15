import torch
import torch.nn as nn
import math
from typing import Tuple


class DrugCellCrossAttention(nn.Module):
    """Conditions drug representations on the cell line transcriptomics using cross-attention."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        if d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {d_ff}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.head_dim = d_model // n_heads

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def project_cell_kv(self, cell_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project cell-line token embeddings into multi-head K and V tensors once."""
        B = cell_emb.size(0)
        K = self.k_proj(cell_emb).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(cell_emb).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        return K, V

    def _attend_with_kv(self, drug_emb: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        """Condition a single drug embedding using pre-projected cell K and V tensors."""
        B = drug_emb.size(0)
        q = drug_emb.unsqueeze(1)
        Q = self.q_proj(q).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        attn_out = torch.matmul(attn_weights, V)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, self.d_model)
        attn_out = self.out_proj(attn_out)

        x = self.norm1(q + attn_out)
        out = x + self.ffn(self.norm2(x))
        return out.squeeze(1)

    def forward_pair(
        self, drug_a_emb: torch.Tensor, drug_b_emb: torch.Tensor, cell_emb: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Condition Drug A and Drug B independently while sharing K and V projections."""
        K, V = self.project_cell_kv(cell_emb)
        cond_a = self._attend_with_kv(drug_a_emb, K, V)
        cond_b = self._attend_with_kv(drug_b_emb, K, V)
        return cond_a, cond_b

    def forward(self, drug_emb: torch.Tensor, cell_emb: torch.Tensor) -> torch.Tensor:
        K, V = self.project_cell_kv(cell_emb)
        return self._attend_with_kv(drug_emb, K, V)
