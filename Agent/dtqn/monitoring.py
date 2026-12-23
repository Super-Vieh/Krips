import json
import os
from dataclasses import dataclass, fields

import numpy as np
import torch as T

from Agent.dtqn.cards import card_distribution_loss, select_aux_targets


@dataclass
class MonitoringConfig:
    enabled: bool = False
    probe_interval: int = 0
    probe_batch_size: int = 32
    probe_seed: int = 1234
    collection_sample_every: int = 0
    gap_threshold: float = 0.01
    gap_relative_threshold: float = 0.05
    entropy_collapse_threshold: float = 0.25
    entropy_flat_threshold: float = 0.95
    q_last_ratio_warn: float = 5.0
    gap_fraction_warn: float = 0.5
    td_positive_warn: float = 0.75
    context_delta_q_min: float = 1e-5
    history_ablation: bool = True
    history_keep_steps: int = 5
    jsonl: bool = True

    @classmethod
    def from_value(cls, value) -> "MonitoringConfig":
        if value is None:
            return cls()
        if isinstance(value, MonitoringConfig):
            return value
        if isinstance(value, dict):
            names = {f.name for f in fields(cls)}
            data = {k: v for k, v in value.items() if k in names}
            return cls(**data)
        if isinstance(value, bool):
            return cls(enabled=value)
        raise TypeError("monitor must be MonitoringConfig, dict, bool or None")


def _to_float(value) -> float:
    if isinstance(value, T.Tensor):
        return float(value.detach().cpu())
    return float(value)


def _tensor_to_numpy(value) -> np.ndarray:
    if isinstance(value, T.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def compute_q_metrics(
    q_values: np.ndarray,
    legal_mask: np.ndarray | None = None,
    q_target: np.ndarray | None = None,
    td_error: np.ndarray | None = None,
    gap_threshold: float = 0.01,
    gap_relative_threshold: float = 0.05,
) -> dict:
    q = np.asarray(q_values, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    if q.size == 0:
        return {}
    if legal_mask is None:
        legal = np.ones(q.shape, dtype=bool)
    else:
        legal = np.asarray(legal_mask, dtype=bool)
        if legal.shape != q.shape:
            legal = np.broadcast_to(legal, q.shape).copy()
    legal_count = legal.sum(axis=1)
    valid_rows = legal_count > 0
    if not valid_rows.any():
        return {}
    q_valid = q[valid_rows]
    legal_valid = legal[valid_rows]
    masked = np.where(legal_valid, q_valid, -np.inf)
    sorted_q = np.sort(masked, axis=1)
    top1 = sorted_q[:, -1]
    if q.shape[1] >= 2:
        top2 = sorted_q[:, -2]
    else:
        top2 = top1.copy()
    multi = legal_valid.sum(axis=1) >= 2
    gap = np.where(multi & np.isfinite(top2), top1 - top2, 0.0)
    abs_top1 = np.abs(top1) + 1e-8
    max_shift = np.max(masked, axis=1, keepdims=True)
    exp_q = np.where(legal_valid, np.exp(masked - max_shift), 0.0)
    sum_exp = np.maximum(exp_q.sum(axis=1, keepdims=True), 1e-12)
    probs = exp_q / sum_exp
    log_probs = np.where(probs > 0, np.log(np.maximum(probs, 1e-12)), 0.0)
    policy_entropy = -(probs * log_probs).sum(axis=1)
    q_std = np.where(
        legal_valid, q_valid, np.nan
    )
    q_std = np.nanstd(q_std, axis=1)
    q_min = np.where(legal_valid, q_valid, np.inf).min(axis=1)
    gap_rel = gap / abs_top1
    metrics = {
        "q_abs_mean": float(np.mean(np.abs(top1))),
        "q_std_mean": float(np.mean(q_std)),
        "q_max_mean": float(np.mean(top1)),
        "q_min_mean": float(np.mean(q_min)),
        "q_gap_mean": float(np.mean(gap)),
        "q_gap_p10": float(np.percentile(gap, 10)),
        "q_gap_p50": float(np.percentile(gap, 50)),
        "q_gap_p90": float(np.percentile(gap, 90)),
        "q_gap_rel_mean": float(np.mean(gap_rel)),
        "q_gap_lt_threshold_frac": float(np.mean(gap < gap_threshold)),
        "q_gap_rel_lt_threshold_frac": float(
            np.mean(gap_rel < gap_relative_threshold)
        ),
        "q_gap_to_std_mean": float(
            np.mean(gap / (q_std + 1e-8))
        ),
        "q_policy_entropy_mean": float(np.mean(policy_entropy)),
        "q_count": float(q.shape[0]),
    }
    if q_target is not None:
        target = np.asarray(q_target, dtype=np.float64)
        if target.ndim == 1:
            target = target[None, :]
        if target.shape == q.shape:
            target_valid = target[valid_rows]
            target_masked = np.where(legal_valid, target_valid, -np.inf)
            online_argmax = np.argmax(masked, axis=1)
            row_index = np.arange(q_valid.shape[0])
            target_at_online = target_valid[row_index, online_argmax]
            target_max = np.max(target_masked, axis=1)
            target_argmax = np.argmax(target_masked, axis=1)
            metrics["q_target_max_minus_online_action_mean"] = float(
                np.mean(target_max - target_at_online)
            )
            metrics["q_online_target_argmax_agree"] = float(
                np.mean(online_argmax == target_argmax)
            )
    if td_error is not None:
        td = np.asarray(td_error, dtype=np.float64).reshape(-1)
        td = td[np.isfinite(td)]
        if td.size:
            metrics["q_td_error_mean"] = float(np.mean(td))
            metrics["q_td_error_std"] = float(np.std(td))
            metrics["q_td_error_p95"] = float(np.percentile(td, 95))
            metrics["q_td_error_positive_frac"] = float(np.mean(td > 0))
    return metrics


def compute_attention_metrics(
    layer_stats: list[dict | None],
    collapse_threshold: float = 0.25,
    flat_threshold: float = 0.95,
) -> dict:
    metrics: dict[str, float] = {}
    aggregates: dict[str, list[float]] = {}
    for layer_index, stats in enumerate(layer_stats):
        if not stats:
            continue
        for key, value in stats.items():
            if isinstance(value, T.Tensor) and value.numel() > 1:
                continue
            if isinstance(value, np.ndarray) and value.size > 1:
                continue
            number = _to_float(value)
            metrics[f"attn/layer{layer_index}/{key}"] = number
            aggregates.setdefault(key, []).append(number)
    for key, values in aggregates.items():
        metrics[f"attn/mean/{key}"] = float(np.mean(values))
    entropy_norm = metrics.get("attn/mean/entropy_norm_mean")
    if entropy_norm is not None:
        metrics["attn/agg/entropy_norm_mean"] = entropy_norm
        metrics["attn/agg/collapse_flag"] = float(
            entropy_norm < collapse_threshold
        )
        metrics["attn/agg/flat_flag"] = float(
            entropy_norm > flat_threshold
        )
    last_norm = metrics.get("attn/mean/entropy_norm_last")
    if last_norm is not None:
        metrics["attn/agg/last_collapse_flag"] = float(
            last_norm < collapse_threshold
        )
        metrics["attn/agg/last_flat_flag"] = float(
            last_norm > flat_threshold
        )
    return metrics


def compute_attention_histograms(
    layer_stats: list[dict | None],
) -> dict:
    histograms: dict[str, np.ndarray] = {}
    for layer_index, stats in enumerate(layer_stats):
        if not stats:
            continue
        for key, value in stats.items():
            if isinstance(value, T.Tensor) and value.numel() > 1:
                histograms[f"attn/layer{layer_index}/{key}"] = (
                    value.detach().float().cpu().numpy()
                )
            elif isinstance(value, np.ndarray) and value.size > 1:
                histograms[f"attn/layer{layer_index}/{key}"] = value
    return histograms


class MonitoringSuite:
    def __init__(self, config=None) -> None:
        self.config = MonitoringConfig.from_value(config)
        self._collection_sums: dict[str, float] = {}
        self._collection_counts: dict[str, int] = {}
        self._collection_calls: int = 0
        self.events: list[str] = []
        self.jsonl_path: str | None = None
        self._pending_histograms: dict[str, np.ndarray] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def set_jsonl_path(self, path: str | None) -> None:
        self.jsonl_path = path

    def _accumulate_collection(self, prefix: str, metrics: dict) -> None:
        for key, value in metrics.items():
            name = f"{prefix}{key}"
            if not np.isfinite(value):
                continue
            self._collection_sums[name] = (
                self._collection_sums.get(name, 0.0) + float(value)
            )
            self._collection_counts[name] = self._collection_counts.get(name, 0) + 1

    def collection_sample_due(self) -> bool:
        if not self.enabled or self.config.collection_sample_every <= 0:
            return False
        self._collection_calls += 1
        return (
            self._collection_calls % self.config.collection_sample_every == 0
        )

    def on_q_last_masks(
        self,
        q_last,
        legal_mask,
        epsilon: float,
        selected_actions,
    ) -> None:
        q = _tensor_to_numpy(q_last)
        if q.ndim != 2:
            return
        if isinstance(legal_mask, T.Tensor):
            mask = legal_mask.detach().cpu().numpy().astype(bool)
        else:
            mask = np.asarray(legal_mask, dtype=bool)
        if mask.shape != q.shape:
            return
        if isinstance(selected_actions, T.Tensor):
            selected = (
                selected_actions.detach().cpu().numpy().astype(np.int64)
            )
        else:
            selected = np.asarray(selected_actions, dtype=np.int64)
        metrics = compute_q_metrics(
            q,
            mask,
            gap_threshold=self.config.gap_threshold,
            gap_relative_threshold=self.config.gap_relative_threshold,
        )
        metrics["q_epsilon"] = float(epsilon)
        if selected.size:
            valid = (selected >= 0) & (selected < q.shape[1])
            rows = np.arange(min(selected.shape[0], q.shape[0]))
            if valid.shape[0] >= rows.shape[0]:
                valid = valid[: rows.shape[0]]
                values = q[
                    rows,
                    selected[: rows.shape[0]].clip(0, q.shape[1] - 1),
                ]
                values = values[valid[: rows.shape[0]]]
                if values.size:
                    metrics["q_selected_mean"] = float(values.mean())
        self._accumulate_collection("collection/", metrics)

    def on_q_last(
        self,
        q_last,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
        selected_actions: list[int],
    ) -> None:
        if not self.collection_sample_due():
            return
        q = _tensor_to_numpy(q_last)
        if q.ndim != 2:
            return
        mask = np.zeros(q.shape, dtype=bool)
        for row, actions in enumerate(legal_actions_per_sample):
            if row < mask.shape[0] and actions:
                mask[row, actions] = True
        self.on_q_last_masks(q_last, mask, epsilon, selected_actions)

    def pop_collection_metrics(self) -> dict:
        result = {}
        for key, total in self._collection_sums.items():
            count = self._collection_counts.get(key, 1)
            result[key] = total / count
        self._collection_sums = {}
        self._collection_counts = {}
        return result

    def _build_legal_last(
        self, prepared: list[dict], max_len: int, action_count: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        batch = len(prepared)
        legal_all = np.zeros((batch, max_len, action_count), dtype=bool)
        lengths = np.zeros(batch, dtype=np.int64)
        for row, sequence in enumerate(prepared):
            length = sequence["length"]
            lengths[row] = length
            legal_all[row, :length] = sequence["legal_mask"]
        legal_last = np.zeros((batch, action_count), dtype=bool)
        for row in range(batch):
            legal_last[row] = legal_all[row, lengths[row] - 1]
        return legal_all, legal_last, lengths

    def probe(self, agent, sequences: list[dict]) -> dict:
        if not self.enabled or not sequences:
            return {}
        prepared = agent.sequence_preparer.prepare_batch(sequences)
        tensors = agent.batch_store.build(prepared)
        device = tensors.observations.device
        observations = tensors.observations
        actions = tensors.actions
        lengths_t = tensors.lengths
        max_len = tensors.max_len
        compact = tensors.compact
        batch = observations.size(0)
        model_actions = T.zeros_like(actions) if max_len == 1 else actions
        action_count = agent.nn.ffn[-1].out_features
        legal_all, legal_last, lengths_np = self._build_legal_last(
            prepared, max_len, action_count
        )
        forward_nn = agent.precision.forward_nn
        was_training = forward_nn.training
        forward_nn.eval()
        metrics: dict[str, float] = {}
        try:
            with T.no_grad():
                q_values, extras = forward_nn(
                    observations,
                    model_actions,
                    return_extras=True,
                    capture_attention=True,
                    valid_lengths=lengths_t,
                )
                next_observations, next_actions = agent.batch_store.next_states(
                    prepared,
                    observations,
                    actions,
                    max_len,
                    compact,
                    slots=tensors.slots,
                )
                online_next_q = forward_nn(next_observations, next_actions)
                if tensors.next_legal_mask is not None:
                    next_legal_mask = tensors.next_legal_mask
                else:
                    next_legal_mask = (
                        agent.batch_store._build_next_legal_mask_cached(
                            prepared, max_len, action_count, device
                        )
                    )
                next_actions_argmax = agent.loss_spec.select_next_actions(
                    online_next_q, next_legal_mask
                )
                if agent.target_nn is not None:
                    target_next = agent.target_nn(
                        next_observations, next_actions
                    )
                    target_current = agent.target_nn(
                        observations, model_actions
                    )
                else:
                    target_next = online_next_q
                    target_current = q_values
                next_q = target_next.gather(
                    -1, next_actions_argmax
                ).squeeze(-1)
                aux = tensors.aux
                if aux is None:
                    aux_np = np.zeros((batch, max_len, 3), dtype=np.float32)
                    for row, sequence in enumerate(prepared):
                        length = sequence["length"]
                        aux_np[row, :length, 0] = sequence["rewards"]
                        aux_np[row, :length, 1] = ~sequence["terminal"]
                        aux_np[row, :length, 2] = sequence["valid"]
                    aux = T.as_tensor(aux_np, dtype=T.float32, device=device)
                gamma_n = agent.gamma ** agent.n_steps
                target_values, valid_mask = agent.loss_spec.compute_targets(
                    next_q,
                    next_legal_mask,
                    aux,
                    q_values.dtype,
                    gamma_n,
                )
                apply_td_lambda = getattr(agent, "apply_td_lambda", None)
                if callable(apply_td_lambda):
                    target_values = apply_td_lambda(
                        q_values,
                        target_current,
                        target_values,
                        tensors,
                        lengths_t,
                    )
                q_selected = q_values.gather(-1, actions).squeeze(-1)
                row_index = T.arange(batch, device=device)
                last_index = (lengths_t - 1).clamp_min(0)
                q_last = _tensor_to_numpy(
                    q_values[row_index, last_index]
                )
                target_last = _tensor_to_numpy(
                    target_current[row_index, last_index]
                )
                q_selected_np = _tensor_to_numpy(q_selected)
                target_values_np = _tensor_to_numpy(target_values)
                valid_np = _tensor_to_numpy(valid_mask) > 0.5
                q_all_np = _tensor_to_numpy(q_values)
                target_all_np = _tensor_to_numpy(target_current)
                positions = np.arange(max_len)
                valid_positions = positions[None, :] < lengths_np[:, None]
                q_flat = q_all_np[valid_positions]
                legal_flat = legal_all[valid_positions]
                target_flat = target_all_np[valid_positions]
                td_mask = valid_positions & valid_np
                td_values = np.where(
                    td_mask,
                    q_selected_np - target_values_np,
                    np.nan,
                )
                q_metrics = compute_q_metrics(
                    q_flat,
                    legal_flat,
                    q_target=target_flat,
                    td_error=td_values[valid_positions],
                    gap_threshold=self.config.gap_threshold,
                    gap_relative_threshold=self.config.gap_relative_threshold,
                )
                for key, value in q_metrics.items():
                    metrics[f"q/{key}"] = value
                last_metrics = compute_q_metrics(
                    q_last,
                    legal_last,
                    q_target=target_last,
                    gap_threshold=self.config.gap_threshold,
                    gap_relative_threshold=self.config.gap_relative_threshold,
                )
                for key, value in last_metrics.items():
                    metrics[f"q_last/{key}"] = value
                q_abs_all = q_metrics.get("q_abs_mean")
                q_last_abs = last_metrics.get("q_abs_mean")
                if q_abs_all is not None and q_last_abs is not None:
                    metrics["q_last/abs_ratio_vs_all"] = float(
                        q_last_abs / (abs(q_abs_all) + 1e-8)
                    )
                other_mask = valid_positions.copy()
                for row in range(batch):
                    if lengths_np[row] > 0:
                        other_mask[row, lengths_np[row] - 1] = False
                if other_mask.any():
                    other_metrics = compute_q_metrics(
                        q_all_np[other_mask],
                        legal_all[other_mask],
                        q_target=target_all_np[other_mask],
                        gap_threshold=self.config.gap_threshold,
                        gap_relative_threshold=self.config.gap_relative_threshold,
                    )
                    for key, value in other_metrics.items():
                        metrics[f"q_other/{key}"] = value
                if "attention_stats" in extras:
                    metrics.update(
                        compute_attention_metrics(
                            extras["attention_stats"],
                            self.config.entropy_collapse_threshold,
                            self.config.entropy_flat_threshold,
                        )
                    )
                    self._pending_histograms = compute_attention_histograms(
                        extras["attention_stats"]
                    )
                temperature_log = getattr(
                    forward_nn,
                    "attention_entropy_temperature",
                    None,
                )
                if temperature_log is not None:
                    temperature = T.exp(temperature_log).clamp(
                        min=forward_nn.attention_entropy_temperature_min,
                        max=forward_nn.attention_entropy_temperature_max,
                    )
                    metrics["attn/tql_temperature"] = _to_float(
                        temperature.mean()
                    )
                    if temperature.ndim == 2:
                        for layer_index in range(temperature.size(0)):
                            metrics[
                                f"attn/layer{layer_index}/tql_temperature_other"
                            ] = _to_float(temperature[layer_index, 0])
                            metrics[
                                f"attn/layer{layer_index}/tql_temperature_last"
                            ] = _to_float(temperature[layer_index, 1])
                    metrics["attn/tql_target_fraction"] = float(
                        forward_nn.attention_entropy_target_fraction
                    )
                if (
                    agent.aux_card_task
                    and "aux_card_logits" in extras
                    and tensors.aux_card_slots is not None
                ):
                    card_slots, card_unseen = select_aux_targets(
                        tensors.aux_card_slots,
                        tensors.aux_card_unseen,
                        extras.get("aux_card_positions"),
                    )
                    _, card_metrics = card_distribution_loss(
                        extras["aux_card_logits"],
                        card_slots,
                        card_unseen,
                        known_weight=getattr(
                            agent,
                            "aux_known_loss_weight",
                            1.0,
                        ),
                    )
                    for key, value in card_metrics.items():
                        metrics[f"aux/card_{key}"] = value
                hidden_state = extras.get("hidden_state")
                if hidden_state is not None:
                    hidden_float = hidden_state.detach().float()
                    metrics["hidden/state_abs_mean"] = float(
                        hidden_float.abs().mean()
                    )
                    metrics["hidden/state_std_mean"] = float(
                        hidden_float.std(dim=-1).mean()
                    )
                    if "aux_card_logits" in extras:
                        positions = extras.get("aux_card_positions")
                        hidden_for_aux = (
                            hidden_state
                            if positions is None
                            else hidden_state.index_select(1, positions)
                        )
                        expected_logits = forward_nn.aux_card_head(
                            hidden_for_aux
                        ).view_as(extras["aux_card_logits"])
                        metrics["hidden/aux_head_consistency"] = float(
                            T.allclose(
                                expected_logits,
                                extras["aux_card_logits"],
                                atol=1e-5,
                                rtol=1e-4,
                            )
                        )
                if (
                    self.config.history_ablation
                    and max_len > self.config.history_keep_steps
                ):
                    keep = max(1, int(self.config.history_keep_steps))
                    abl_obs = observations.clone()
                    abl_actions = model_actions.clone()
                    abl_obs[:, : max_len - keep].zero_()
                    abl_actions[:, : max_len - keep].zero_()
                    q_abl = forward_nn(abl_obs, abl_actions)
                    q_abl_last = _tensor_to_numpy(
                        q_abl[row_index, last_index]
                    )
                    legal_values = legal_last
                    delta = np.abs(q_last - q_abl_last)
                    delta_legal = delta[legal_values]
                    if delta_legal.size:
                        metrics["context/delta_q_mean_abs"] = float(
                            np.mean(delta_legal)
                        )
                        online_argmax = np.argmax(
                            np.where(legal_last, q_last, -np.inf), axis=1
                        )
                        abl_argmax = np.argmax(
                            np.where(legal_last, q_abl_last, -np.inf), axis=1
                        )
                        metrics["context/argmax_flip_frac"] = float(
                            np.mean(online_argmax != abl_argmax)
                        )
        finally:
            if was_training:
                forward_nn.train()
        return metrics

    def apply_thresholds(self, metrics: dict) -> list[str]:
        events = []
        collapse = metrics.get("attn/agg/collapse_flag")
        if collapse is not None and collapse > 0.5:
            events.append("attention_collapse")
        flat = metrics.get("attn/agg/flat_flag")
        if flat is not None and flat > 0.5:
            events.append("attention_flat")
        gap_frac = metrics.get("q/q_gap_rel_lt_threshold_frac")
        if gap_frac is None:
            gap_frac = metrics.get("q/q_gap_lt_threshold_frac")
        if gap_frac is not None and gap_frac > self.config.gap_fraction_warn:
            events.append("small_action_gap")
        q_ratio = metrics.get("q_last/abs_ratio_vs_all")
        if (
            q_ratio is not None
            and q_ratio > self.config.q_last_ratio_warn
        ):
            events.append("q_last_divergence")
        td_pos = metrics.get("q/q_td_error_positive_frac")
        if td_pos is not None and td_pos > self.config.td_positive_warn:
            events.append("td_positive_bias")
        delta_q = metrics.get("context/delta_q_mean_abs")
        if (
            delta_q is not None
            and delta_q < self.config.context_delta_q_min
        ):
            events.append("context_not_used")
        self.events = events
        for event in events:
            metrics[f"monitor/event_{event}"] = 1.0
        return events

    def write_metrics(
        self,
        tensorboard,
        step: int,
        metrics: dict,
        round_index: int | None = None,
    ) -> None:
        if not self.enabled or not metrics:
            return
        tagged = dict(metrics)
        if round_index is not None:
            tagged["monitor/round_index"] = float(round_index)
        if hasattr(tensorboard, "log_monitor"):
            tensorboard.log_monitor(step, tagged)
        if self._pending_histograms and hasattr(
            tensorboard, "log_monitor_histogram"
        ):
            for name, values in self._pending_histograms.items():
                tensorboard.log_monitor_histogram(step, name, values)
            self._pending_histograms = {}
        if self.config.jsonl:
            directory = getattr(tensorboard, "file_dir", None)
            if directory is not None:
                path = os.path.join(directory, "monitor.jsonl")
                record = {"step": int(step), **tagged}
                with open(path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
