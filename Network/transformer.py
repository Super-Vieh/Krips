import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerLayer(nn.Module):
    """Create a single transformer block. DTQN may stack multiple blocks.

    Args:
        num_heads:  Number of heads to use for MultiHeadAttention.
        embed_size: The dimensionality of the layer.
        history_len:The maximum number of observations to take in.
        dropout:    Dropout percentage.
        attn_gate:  The combine layer after the attention submodule.
        mlp_gate:  The combine layer after the feedforward submodule.
    """

    def __init__(
        self,
        num_heads: int,
        embed_size: int,
        history_len: int,
        dropout: float,
        attn_gate,
        mlp_gate,
    ):
        super().__init__()
        self.layernorm1 = nn.LayerNorm(embed_size)
        self.layernorm2 = nn.LayerNorm(embed_size)

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.ReLU(),
            nn.Linear(4 * embed_size, embed_size),
            nn.Dropout(dropout),
        )
        self.attn_gate = attn_gate
        self.mlp_gate = mlp_gate
        # Just storage for attention weights for visualization
        self.alpha = None

        # Set up causal masking for attention
        self.attn_mask = nn.Parameter(
            torch.triu(torch.ones(history_len, history_len), diagonal=1),
            requires_grad=False,
        )
        self.attn_mask[self.attn_mask.bool()] = -float("inf")
        # The mask will look like:
        # [0, -inf, -inf, ..., -inf]
        # [0,    0, -inf, ..., -inf]
        # ...
        # [0,    0,    0, ...,    0]
        # Where 0 means that timestep is allowed to attend.
        # So the first timestep can attend only to the first timestep
        # and the last timestep can attend to all observations.

    def _self_attention(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.attention
        if (
            attention.dropout != 0.0
            or attention.bias_k is not None
            or attention.bias_v is not None
            or attention.add_zero_attn
            or not attention._qkv_same_embed_dim
        ):
            result, self.alpha = attention(
                x,
                x,
                x,
                attn_mask=self.attn_mask[: x.size(1), : x.size(1)],
                need_weights=False,
                average_attn_weights=False,  # Only affects self.alpha for visualizations
            )
            return result
        batch, seq, embed = x.shape
        num_heads = attention.num_heads
        head_dim = embed // num_heads
        q, k, v = F.linear(x, attention.in_proj_weight, attention.in_proj_bias).chunk(
            3, dim=-1
        )
        q = q.view(batch, seq, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch, seq, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch, seq, num_heads, head_dim).transpose(1, 2)
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        output = output.transpose(1, 2).reshape(batch, seq, embed)
        self.alpha = None
        return attention.out_proj(output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self._self_attention(x)
        # Skip connection then LayerNorm
        x = self.attn_gate(x, F.relu(attention))
        x = self.layernorm1(x)
        ffn = self.ffn(x)
        # Skip connection then LayerNorm
        x = self.mlp_gate(x, F.relu(ffn))
        x = self.layernorm2(x)
        return x


class TransformerIdentityLayer(TransformerLayer):
    """Create a single transformer block. DTQN may stack multiple blocks.
    Uses the Identity map reordering from GTrXL.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm1 = self.layernorm1(x)
        attention = self._self_attention(x_norm1)
        # Skip connection
        x = self.attn_gate(x, F.relu(attention))
        x_norm2 = self.layernorm2(x)
        ffn = self.ffn(x_norm2)
        # Skip connection
        x = self.mlp_gate(x, F.relu(ffn))
        return x
