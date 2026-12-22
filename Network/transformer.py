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
        qk_norm: str = "none",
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
        self.qk_norm = qk_norm
        self.last_attention_stats = None
        self.last_attention_entropy = None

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

    def _linear_noisy(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        noise_std: float | None,
    ) -> torch.Tensor:
        if noise_std is None or noise_std == 0.0:
            return F.linear(x, weight, bias)
        noisy_weight = weight + torch.randn_like(weight) * noise_std
        noisy_bias = None
        if bias is not None:
            noisy_bias = bias + torch.randn_like(bias) * noise_std
        return F.linear(x, noisy_weight, noisy_bias)

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.qk_norm == "layernorm":
            q = F.layer_norm(q, (q.shape[-1],), eps=1e-6)
            k = F.layer_norm(k, (k.shape[-1],), eps=1e-6)
        elif self.qk_norm == "rmsnorm":
            q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return q, k

    def _attention_statistics(
        self,
        probs: torch.Tensor,
        raw_scores: torch.Tensor,
        valid_lengths: torch.Tensor | None,
        last_k: int = 3,
    ) -> dict:
        with torch.no_grad():
            batch, heads, seq_len, _ = probs.shape
            device = probs.device
            entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
            if valid_lengths is not None:
                positions = torch.arange(seq_len, device=device)
                valid = positions.unsqueeze(0) < valid_lengths.unsqueeze(1)
            else:
                valid = torch.ones(
                    (batch, seq_len), dtype=torch.bool, device=device
                )
            valid_heads = valid.unsqueeze(1).expand(batch, heads, seq_len)
            entropy_valid = entropy[valid_heads]
            max_entropy = torch.log(
                torch.arange(seq_len, device=device, dtype=entropy.dtype) + 1.0
            ).clamp_min(1e-6)
            normalized = entropy / max_entropy.view(1, 1, seq_len)
            norm_valid = normalized[valid_heads]
            if entropy_valid.numel() == 0:
                zero = torch.zeros((), device=device)
                return {
                    "entropy_mean": zero,
                    "entropy_norm_mean": zero,
                    "entropy_norm_p10": zero,
                    "entropy_last": zero,
                    "entropy_other": zero,
                    "entropy_norm_last": zero,
                    "entropy_norm_other": zero,
                    "effective_tokens_mean": zero,
                    "max_weight_mean": zero,
                    "last_k_mass_mean": zero,
                    "history_mass_mean": zero,
                    "logit_std": zero,
                    "logit_absmax": zero,
                }
            last_positions = (
                (valid_lengths - 1).clamp_min(0)
                if valid_lengths is not None
                else torch.full(
                    (batch,), seq_len - 1, dtype=torch.long, device=device
                )
            )
            batch_idx = torch.arange(batch, device=device)
            entropy_last = entropy[:, :, :][
                batch_idx, :, last_positions
            ].to(entropy.dtype).mean()
            norm_last = normalized[:, :, :][
                batch_idx, :, last_positions
            ].mean()
            other_mask = valid.clone()
            other_mask[batch_idx, last_positions] = False
            other_mask[:, 0] = False
            if other_mask.any():
                entropy_other = entropy[other_mask.unsqueeze(1).expand_as(entropy)].mean()
                norm_other = normalized[
                    other_mask.unsqueeze(1).expand_as(normalized)
                ].mean()
            else:
                entropy_other = entropy_last
                norm_other = norm_last
            position = valid.sum(dim=1)
            last_pos_index = (position - 1).clamp_min(0)
            key_pos = torch.arange(seq_len, device=device)
            key_mask = key_pos.unsqueeze(0) <= last_pos_index.unsqueeze(1)
            recent_mask = (
                (key_pos.unsqueeze(0) <= last_pos_index.unsqueeze(1))
                & (
                    key_pos.unsqueeze(0)
                    >= (last_pos_index.unsqueeze(1) - last_k + 1)
                )
            )
            row_probs = probs.mean(dim=1)
            recent_mass = (
                row_probs * recent_mask.unsqueeze(1).to(row_probs.dtype)
            ).sum(dim=-1)
            recent_valid_mask = valid & key_mask
            last_k_mass = recent_mass[recent_valid_mask].mean()
            history_mass = (1.0 - recent_mass)[recent_valid_mask].mean()
            max_weight = probs.amax(dim=-1)[valid_heads].mean()
            effective_tokens = entropy_valid.exp().mean()
            mask_bool = self.attn_mask[:seq_len, :seq_len].bool()
            score_valid = raw_scores.masked_fill(
                mask_bool.view(1, 1, seq_len, seq_len), 0.0
            )
            raw_pair_mask = valid.unsqueeze(1).expand(batch, heads, seq_len).unsqueeze(-1) & (
                ~mask_bool.view(1, 1, seq_len, seq_len)
            )
            selected_scores = score_valid[raw_pair_mask]
            if selected_scores.numel() == 0:
                logit_std = torch.zeros((), device=device)
                logit_absmax = torch.zeros((), device=device)
            else:
                logit_std = selected_scores.std()
                logit_absmax = selected_scores.abs().amax()
            return {
                "entropy_mean": entropy_valid.mean(),
                "entropy_norm_mean": norm_valid.mean(),
                "entropy_norm_p10": torch.quantile(norm_valid.float(), 0.1),
                "entropy_last": entropy_last,
                "entropy_other": entropy_other,
                "entropy_norm_last": norm_last,
                "entropy_norm_other": norm_other,
                "effective_tokens_mean": effective_tokens,
                "max_weight_mean": max_weight,
                "last_k_mass_mean": last_k_mass,
                "history_mass_mean": history_mass,
                "logit_std": logit_std,
                "logit_absmax": logit_absmax,
            }

    def _self_attention(
        self,
        x: torch.Tensor,
        noise_std: float | None = None,
        capture_attention: bool = False,
        return_entropy: bool = False,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = self.attention
        self.last_attention_stats = None
        self.last_attention_entropy = None
        need_probs = capture_attention or return_entropy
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
        proj = self._linear_noisy(
            x,
            attention.in_proj_weight,
            attention.in_proj_bias,
            noise_std,
        )
        q, k, v = proj.chunk(3, dim=-1)
        q = q.view(batch, seq, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch, seq, num_heads, head_dim).transpose(1, 2)
        v = v.view(batch, seq, num_heads, head_dim).transpose(1, 2)
        q, k = self._apply_qk_norm(q, k)
        if not need_probs:
            output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            output = output.transpose(1, 2).reshape(batch, seq, embed)
            self.alpha = None
            if noise_std is None or noise_std == 0.0:
                return attention.out_proj(output)
            return self._linear_noisy(
                output,
                attention.out_proj.weight,
                attention.out_proj.bias,
                noise_std,
            )
        scale = head_dim ** -0.5
        raw_scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        mask = self.attn_mask[:seq, :seq].to(raw_scores.dtype)
        scores = raw_scores + mask
        probs = torch.softmax(scores, dim=-1)
        if attention.dropout != 0.0 and self.training:
            probs = F.dropout(probs, p=attention.dropout, training=self.training)
        if return_entropy:
            entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1)
            self.last_attention_entropy = entropy
        if capture_attention:
            self.last_attention_stats = self._attention_statistics(
                probs.detach(), raw_scores.detach(), valid_lengths
            )
        output = torch.matmul(probs, v)
        output = output.transpose(1, 2).reshape(batch, seq, embed)
        if capture_attention:
            self.alpha = probs.detach()
        else:
            self.alpha = None
        if noise_std is None or noise_std == 0.0:
            return attention.out_proj(output)
        return self._linear_noisy(
            output,
            attention.out_proj.weight,
            attention.out_proj.bias,
            noise_std,
        )

    def _ffn_forward(self, x: torch.Tensor, noise_std: float | None) -> torch.Tensor:
        if noise_std is None or noise_std == 0.0:
            return self.ffn(x)
        result = x
        for module in self.ffn:
            if isinstance(module, nn.Linear):
                result = self._linear_noisy(
                    result, module.weight, module.bias, noise_std
                )
            else:
                result = module(result)
        return result

    def forward(
        self,
        x: torch.Tensor,
        noise_std: float | None = None,
        capture_attention: bool = False,
        return_entropy: bool = False,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attention = self._self_attention(
            x,
            noise_std=noise_std,
            capture_attention=capture_attention,
            return_entropy=return_entropy,
            valid_lengths=valid_lengths,
        )
        # Skip connection then LayerNorm
        x = self.attn_gate(x, F.relu(attention))
        x = self.layernorm1(x)
        ffn = self._ffn_forward(x, noise_std)
        # Skip connection then LayerNorm
        x = self.mlp_gate(x, F.relu(ffn))
        x = self.layernorm2(x)
        return x


class TransformerIdentityLayer(TransformerLayer):
    """Create a single transformer block. DTQN may stack multiple blocks.
    Uses the Identity map reordering from GTrXL.
    """

    def forward(
        self,
        x: torch.Tensor,
        noise_std: float | None = None,
        capture_attention: bool = False,
        return_entropy: bool = False,
        valid_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_norm1 = self.layernorm1(x)
        attention = self._self_attention(
            x_norm1,
            noise_std=noise_std,
            capture_attention=capture_attention,
            return_entropy=return_entropy,
            valid_lengths=valid_lengths,
        )
        # Skip connection
        x = self.attn_gate(x, F.relu(attention))
        x_norm2 = self.layernorm2(x)
        ffn = self._ffn_forward(x_norm2, noise_std)
        # Skip connection
        x = self.mlp_gate(x, F.relu(ffn))
        return x
