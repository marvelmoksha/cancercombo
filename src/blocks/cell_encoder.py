import torch
import torch.nn as nn

class CellLineEncoder(nn.Module):
    """Cell-Line Expression Encoder.

    The Cell-Line Expression Encoder transforms the 976-dimensional cell-line
    gene-expression vector into 300 learned latent tokens, each with a
    256-dimensional representation. These tokens provide learned contextual
    representations of the cell line and are subsequently used by the drug-cell
    cross-attention mechanism.

    Notes:
        - The 300 tokens are learned latent representations.
        - They are not mapped to 300 known biological pathways.
        - No explicit Reactome pathway membership matrix is used by this encoder.
        - No pathway-specific gene aggregation or pathway hierarchy is implemented
          in this component.
        - Attention over these tokens must not be interpreted as pathway-specific
          biological attention without additional validation.
    """

    def __init__(
        self,
        in_dim: int = 976,
        d_model: int = 256,
        n_cell_tokens: int = 300,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_cell_tokens = n_cell_tokens

        self.expression_to_token_scores = nn.Linear(in_dim, n_cell_tokens)
        self.token_score_projection = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_cell_tokens, n_cell_tokens),
            nn.LayerNorm(n_cell_tokens),
        )
        self.cell_token_embeddings = nn.Parameter(torch.randn(n_cell_tokens, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform a 976-D gene-expression vector into 300 learned latent tokens.

        Args:
            x: Gene-expression tensor of shape (B, in_dim) (expected in_dim = 976).

        Returns:
            torch.Tensor: Learned cell-line latent tokens of shape (B, 300, d_model).
        """
        cell_token_scores = self.token_score_projection(self.expression_to_token_scores(x))
        return cell_token_scores.unsqueeze(-1) * self.cell_token_embeddings.unsqueeze(0)
