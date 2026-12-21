import torch as T
import torch.nn.functional as F


class LossSpec:
    def __init__(self, loss_name: str = "mse") -> None:
        self.loss_name = loss_name

    def select_next_actions(
        self,
        online_next_q: T.Tensor,
        next_legal_mask: T.Tensor,
    ) -> T.Tensor:
        masked = online_next_q.masked_fill(~next_legal_mask, float("-inf"))
        return masked.argmax(dim=-1, keepdim=True)

    def compute_targets(
        self,
        next_q: T.Tensor,
        next_legal_mask: T.Tensor,
        aux: T.Tensor,
        target_dtype: T.dtype,
        gamma_n: float,
    ) -> tuple[T.Tensor, T.Tensor]:
        has_next_legal = next_legal_mask.any(dim=-1)
        next_q = T.where(
            has_next_legal,
            next_q.to(target_dtype),
            T.zeros_like(next_q, dtype=target_dtype),
        )
        if aux.dtype != target_dtype:
            aux = aux.to(target_dtype)
        rewards = aux[..., 0]
        nonterminal = aux[..., 1]
        valid_mask = aux[..., 2] > 0.5
        target_values = rewards + next_q * gamma_n * nonterminal
        return target_values, valid_mask

    def per_element_loss(
        self,
        q_values: T.Tensor,
        target_values: T.Tensor,
    ) -> T.Tensor:
        if self.loss_name in ("smooth_l1", "huber"):
            return F.smooth_l1_loss(q_values, target_values, reduction="none")
        if self.loss_name == "l1":
            return F.l1_loss(q_values, target_values, reduction="none")
        difference = q_values - target_values
        return difference * difference

    def aggregate_loss(
        self,
        loss_values: T.Tensor,
        valid_mask: T.Tensor,
        counts: list[int] | None,
        full_mask: bool,
        max_len: int,
        masked: bool = False,
    ) -> T.Tensor:
        if counts is None:
            if full_mask:
                return loss_values.mean()
            if masked:
                mask_float = valid_mask.to(loss_values.dtype)
                return (loss_values * mask_float).sum() / mask_float.sum()
            return loss_values[valid_mask].mean()
        weights = T.as_tensor(
            counts, dtype=loss_values.dtype, device=loss_values.device
        ).unsqueeze(1)
        if full_mask:
            return (loss_values * weights).sum() / (weights.sum() * max_len)
        valid_weights = weights * valid_mask.to(loss_values.dtype)
        return (loss_values * valid_weights).sum() / valid_weights.sum()


class DoubleDQNLossSpec(LossSpec):
    pass
