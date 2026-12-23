import os

import numpy as np
import torch as T

from Agent import Agent
from Agent.dtqn.cards import card_distribution_loss, select_aux_targets
from Agent.dtqn import (
    ActionRing,
    ActionSelector,
    AsyncFiniteGuard,
    BatchStore,
    CompiledEngine,
    DoubleDQNLossSpec,
    GradientUpdater,
    LossSpec,
    MonitoringSuite,
    PrecisionBridge,
    SequencePreparer,
    WindowedTargetProvider,
)
from Network import DTQN
from Transitions import Transition


class AgentDTQN(Agent):
    def __init__(
        self,
        nn: DTQN,
        target_nn: DTQN | None = None,
        learning_rate: float = 0.0003,
        gamma: float = 0.99,
        history: int = 50,
        gradient_clip_norm: float | None = 1.0,
        target_update_frequency: int = 10_000,
        n_steps: int = 1,
        td_lambda: float = 0.0,
        loss: str = "mse",
        loss_spec: LossSpec | None = None,
        action_selector: ActionSelector | None = None,
        aux_loss_weight: float = 0.0,
        bc_anchor_weight: float = 0.0,
        aux_known_loss_weight: float = 1.0,
        aux_task_interval: int = 1,
        monitor=None,
        window_size: int = 0,
        deep_window_size: int = 0,
        deep_window_noise_std: float = 0.05,
        deep_window_passes: int = 5,
        deep_window_probe_batch: int = 64,
        deep_window_uncertainty: bool = True,
    ) -> None:
        if history < 1:
            raise ValueError("history must be at least 1")
        if target_update_frequency < 1:
            raise ValueError("target_update_frequency must be at least 1")
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        if not 0.0 <= float(td_lambda) <= 1.0:
            raise ValueError("td_lambda must be between 0 and 1")
        if float(bc_anchor_weight) < 0.0:
            raise ValueError("bc_anchor_weight must be non-negative")
        self.nn: DTQN = nn
        self.target_nn: DTQN | None = target_nn
        self.gamma: float = gamma
        self.history: int = history
        self.n_steps: int = n_steps
        self.td_lambda: float = float(td_lambda)
        self.loss_name: str = loss
        self.aux_loss_weight: float = float(aux_loss_weight)
        self.bc_anchor_weight: float = float(bc_anchor_weight)
        self.aux_known_loss_weight: float = float(aux_known_loss_weight)
        self.aux_task_interval: int = max(1, int(aux_task_interval))
        self.last_aux_metrics: dict[str, float] = {}
        self.last_loss_metrics: dict[str, float] = {}
        self.collect_aux_metrics: bool = True
        self.collect_loss_metrics: bool = True
        self.use_attention_entropy: bool = bool(
            getattr(nn, "use_attention_entropy", False)
        )
        self.aux_card_task: bool = bool(
            getattr(nn, "aux_card_task", False)
        )
        self.gradient_clip_norm: float | None = gradient_clip_norm
        self.target_update_frequency: int = target_update_frequency
        self.num_train_steps: int = 0
        self.optimizer: T.optim.Optimizer = T.optim.Adam(
            self.nn.parameters(), lr=learning_rate
        )
        if self.target_nn is not None:
            self.target_nn.eval()
        self._selection_needs_eval = any(
            isinstance(module, T.nn.Dropout) and module.p > 0
            for module in self.nn.modules()
        )
        self.sequence_preparer = SequencePreparer(
            nn, history, n_steps, gamma
        )
        self.batch_store = BatchStore(nn, target_nn, n_steps)
        self.window_provider = WindowedTargetProvider(
            nn,
            window_size=window_size,
            deep_window_size=deep_window_size,
            deep_window_noise_std=deep_window_noise_std,
            deep_window_passes=deep_window_passes,
            deep_window_probe_batch=deep_window_probe_batch,
            deep_window_uncertainty=deep_window_uncertainty,
        )
        self._window_enabled = bool(self.window_provider.enabled)
        if self._window_enabled:
            self.batch_store.target_evaluator = self.window_provider.evaluate
        self.precision = PrecisionBridge(nn, target_nn is not None)
        self.loss_spec = (
            loss_spec if loss_spec is not None else DoubleDQNLossSpec(loss)
        )
        self.compiled = CompiledEngine(
            nn, self.precision, self.loss_spec, gamma, n_steps
        )
        self.selector = (
            action_selector if action_selector is not None else ActionSelector()
        )
        self.monitor = (
            monitor if isinstance(monitor, MonitoringSuite) else MonitoringSuite(monitor)
        )
        if self.monitor.enabled:
            self.selector.on_q_last = self._on_monitor_q_last
        self.action_ring = ActionRing(
            nn, self.precision, self._selection_needs_eval, self.selector
        )
        if self.monitor.enabled:
            self.action_ring.on_gpu_q_last = self._on_monitor_q_last_gpu
        self.finite_guard = AsyncFiniteGuard()
        self.updater = GradientUpdater(
            nn,
            self.optimizer,
            self.precision,
            gradient_clip_norm,
            self.finite_guard,
        )

    @property
    def _target_version(self) -> int:
        return self.batch_store.target_version

    @property
    def _slot_counter(self) -> int:
        return self.batch_store.slot_count

    @property
    def sequence_slot_count(self) -> int:
        return self.batch_store.slot_count

    @property
    def _compiled_disabled(self) -> bool:
        return self.compiled._compiled_disabled

    @_compiled_disabled.setter
    def _compiled_disabled(self, value: bool) -> None:
        self.compiled._compiled_disabled = value

    def reserve_caches(self, capacity: int, max_len: int) -> None:
        self.batch_store.reserve_caches(capacity, max_len)

    def _on_monitor_q_last(
        self,
        q_last,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
        selected_actions: list[int],
    ) -> None:
        self.monitor.on_q_last(
            q_last, legal_actions_per_sample, epsilon, selected_actions
        )

    def _on_monitor_q_last_gpu(
        self,
        q_last,
        legal_mask,
        epsilon: float,
        selected_actions,
    ) -> None:
        if not self.monitor.collection_sample_due():
            return
        self.monitor.on_q_last_masks(
            q_last, legal_mask, epsilon, selected_actions
        )

    def probe_monitoring(self, sequences: list[dict]) -> dict:
        if not self.monitor.enabled:
            return {}
        metrics = self.monitor.probe(self, sequences)
        self.monitor.apply_thresholds(metrics)
        return metrics

    def pop_monitoring_metrics(self) -> dict:
        if not self.monitor.enabled:
            return {}
        return self.monitor.pop_collection_metrics()

    def reset_sequence_cache(self) -> None:
        self.batch_store.reset()
        self.sequence_preparer.clear_cache()

    def init_selection_cache(self, capacity: int) -> None:
        self.action_ring.init_selection_cache(capacity)

    def init_gpu_selection_cache(self, capacity: int) -> None:
        self.action_ring.init_gpu_cache(capacity)

    def enable_compiled_selection(self, dynamic: bool = True) -> None:
        self.action_ring.enable_compiled_forward(dynamic=dynamic)

    def select_action_gpu(
        self,
        observations: T.Tensor,
        legal_mask: T.Tensor,
        active_mask: T.Tensor,
        epsilon: float,
    ) -> T.Tensor:
        return self.action_ring.select_gpu(
            observations, legal_mask, active_mask, epsilon
        )

    def launch_action_ring(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ):
        return self.action_ring.launch(
            indices, observations, legal_actions_per_sample, epsilon
        )

    def finish_action_ring(self, handle) -> list[int]:
        return self.action_ring.finish(handle)

    def select_action_ring(
        self,
        indices: list[int],
        observations: np.ndarray,
        legal_actions_per_sample: list[list[int]],
        epsilon: float,
    ) -> list[int]:
        return self.action_ring.select(
            indices, observations, legal_actions_per_sample, epsilon
        )

    def select_action(self, batch: list[list[Transition]], epsilon: float) -> list[int]:
        if not batch:
            raise ValueError("Empty batch")

        sequences = [list(sequence)[-self.nn.history_len:] for sequence in batch]
        if any(not sequence for sequence in sequences):
            raise ValueError("Empty transition sequence")

        current_legal_actions = [sequence[-1].legal_actions for sequence in sequences]
        if any(not legal_actions for legal_actions in current_legal_actions):
            raise ValueError("No legal actions")

        device = next(self.nn.parameters()).device
        obs_shape = (
            self.nn.obs_dim
            if isinstance(self.nn.obs_dim, tuple)
            else (self.nn.obs_dim,)
        )
        compact = not self.nn.discrete and all(
            sequence[0].state.dtype == np.int8
            and sequence[-1].state.dtype == np.int8
            for sequence in sequences
        )
        max_len = max(len(sequence) for sequence in sequences)
        if compact:
            observations_np = np.zeros(
                (len(sequences), max_len, *obs_shape), dtype=np.int8
            )
            actions_np = np.zeros((len(sequences), max_len, 1), dtype=np.int64)
            lengths: list[int] = []
            for row, sequence in enumerate(sequences):
                length = len(sequence)
                if length:
                    observations_np[row, :length] = [
                        transition.state for transition in sequence
                    ]
                actions_np[row, :length, 0] = [
                    int(transition.action) for transition in sequence
                ]
                lengths.append(length)
            observations = T.as_tensor(observations_np, dtype=T.int8, device=device)
            actions = T.as_tensor(actions_np, dtype=T.long, device=device)
        else:
            observations, actions, lengths = self.batch_store._build_batch(sequences)
        model_actions = T.zeros_like(actions) if max_len == 1 else actions

        forward_nn = self.precision.forward_nn
        was_training = forward_nn.training
        if self._selection_needs_eval:
            forward_nn.eval()
        try:
            with T.no_grad():
                q_values = forward_nn(observations, model_actions)
        finally:
            if self._selection_needs_eval:
                forward_nn.train(was_training)

        row_indices = T.arange(len(sequences), device=device)
        last_indices = T.as_tensor(lengths, dtype=T.long, device=device) - 1
        q_last_tensor = q_values[row_indices, last_indices]
        if q_last_tensor.dtype in (T.float16, T.float32, T.float64):
            q_last = q_last_tensor.cpu().numpy()
        else:
            q_last = q_last_tensor.float().cpu().numpy()
        return self.selector.choose(q_last, current_legal_actions, epsilon)

    def compute_loss(
        self,
        batch: list[list[Transition]],
        include_aux: bool = True,
    ) -> T.Tensor:
        if not batch:
            raise ValueError("Empty batch")
        self.last_aux_metrics = {}
        self.last_loss_metrics = {}

        prepared = self.sequence_preparer.prepare_batch(batch)
        sequences, counts = self.batch_store.deduplicate(prepared)
        tensors = self.batch_store.build(sequences)
        observations = tensors.observations
        actions = tensors.actions
        lengths_t = tensors.lengths
        next_legal_mask = tensors.next_legal_mask
        aux = tensors.aux
        slots = tensors.slots
        compact = tensors.compact
        device = observations.device
        max_len = tensors.max_len
        model_actions = T.zeros_like(actions) if max_len == 1 else actions
        full_mask = (
            max_len <= self.history
            and all(sequence["length"] == max_len for sequence in sequences)
            and all(bool(np.all(sequence["valid"])) for sequence in sequences)
        )
        next_observations, next_actions = self.batch_store.next_states(
            sequences, observations, actions, max_len, compact, slots=slots
        )
        future_present = any(
            sequence.get("future_observations") is not None
            and len(sequence["future_observations"]) > 0
            for sequence in sequences
        )
        forward_nn = self.precision.forward_nn
        diagnostics_due = self.collect_aux_metrics or self.collect_loss_metrics
        compute_aux_card = (
            include_aux
            and self.aux_card_task
            and self.aux_loss_weight > 0
            and (
                self.aux_task_interval <= 1
                or self.num_train_steps % self.aux_task_interval == 0
                or diagnostics_due
            )
        )
        use_extras = self.use_attention_entropy or compute_aux_card
        if (
            compact
            and counts is None
            and self.target_nn is not None
            and (
                self.precision.amp_nn is not None
                or device.type == "cuda"
            )
            and not use_extras
            and not future_present
            and self.td_lambda <= 0.0
            and self.bc_anchor_weight <= 0.0
        ):
            action_count = self.nn.ffn[-1].out_features
            cache = self.batch_store.fill_target_cache(
                sequences, max_len, action_count, device
            )
            compiled_loss = self.compiled.try_loss(
                observations,
                actions,
                next_observations,
                next_actions,
                next_legal_mask,
                aux,
                lengths_t,
                slots,
                cache,
                full_mask,
            )
            if compiled_loss is not None:
                return compiled_loss
        extras = None
        if use_extras:
            q_values, online_next_q, extras = self.compiled.forward_pair_with_extras(
                forward_nn,
                observations,
                model_actions,
                next_observations,
                next_actions,
                valid_lengths=lengths_t,
                compute_aux_card=compute_aux_card,
                share_obs_embedding=not future_present,
            )
        else:
            q_values, online_next_q = self.compiled.forward_pair(
                forward_nn,
                observations,
                model_actions,
                next_observations,
                next_actions,
                (
                    compact
                    or all(
                        sequence["next_observations"] is None
                        for sequence in sequences
                    )
                )
                and not future_present,
            )
        q_selected = q_values.gather(-1, actions).squeeze(-1)
        if q_selected.dtype != self.nn.ffn[0].weight.dtype:
            q_selected = q_selected.to(self.nn.ffn[0].weight.dtype)
        action_count = self.nn.ffn[-1].out_features
        with T.no_grad():
            if next_legal_mask is None:
                next_legal_mask = (
                    self.batch_store._build_next_legal_mask_cached(
                        sequences, max_len, action_count, device
                    )
                )
            next_actions_argmax = self.loss_spec.select_next_actions(
                online_next_q, next_legal_mask
            )
            if self.target_nn is None and not self._window_enabled:
                next_q = online_next_q.gather(-1, next_actions_argmax).squeeze(-1)
            else:
                next_q = self.batch_store.target_next_q_selected(
                    sequences,
                    next_actions_argmax,
                    max_len,
                    action_count,
                    device,
                    slots,
                )
        gamma_n = self.gamma ** self.n_steps
        if not compact:
            aux_np = np.zeros((len(sequences), max_len, 3), dtype=np.float32)
            for row, sequence in enumerate(sequences):
                length = sequence["length"]
                aux_np[row, :length, 0] = sequence["rewards"]
                aux_np[row, :length, 1] = ~sequence["terminal"]
                aux_np[row, :length, 2] = sequence["valid"]
            aux = T.as_tensor(aux_np, dtype=q_selected.dtype, device=device)
        target_values, valid_mask = self.loss_spec.compute_targets(
            next_q, next_legal_mask, aux, q_selected.dtype, gamma_n
        )
        if self.td_lambda > 0.0:
            target_net = (
                self.target_nn
                if self.target_nn is not None
                else forward_nn
            )
            with T.no_grad():
                target_current = target_net(observations, model_actions)
            target_values = self.apply_td_lambda(
                q_values,
                target_current,
                target_values,
                tensors,
                lengths_t,
            )
        loss_values = self.loss_spec.per_element_loss(q_selected, target_values)
        loss = self.loss_spec.aggregate_loss(
            loss_values, valid_mask, counts, full_mask, max_len
        )
        components = {"td_loss": loss.detach()}
        if use_extras and extras is not None:
            if self.use_attention_entropy:
                entropies = extras.get("attention_entropies")
                if entropies is not None and entropies[0] is not None:
                    attention_loss = forward_nn.attention_entropy_losses(
                        entropies, lengths_t
                    )
                    components["attention_loss"] = attention_loss.detach()
                    loss = loss + attention_loss
            if (
                include_aux
                and self.aux_card_task
                and self.aux_loss_weight > 0
                and "aux_card_logits" in extras
                and tensors.aux_card_slots is not None
            ):
                card_slots, card_unseen = select_aux_targets(
                    tensors.aux_card_slots,
                    tensors.aux_card_unseen,
                    extras.get("aux_card_positions"),
                )
                aux_loss, aux_metrics = card_distribution_loss(
                    extras["aux_card_logits"],
                    card_slots,
                    card_unseen,
                    known_weight=self.aux_known_loss_weight,
                    compute_metrics=self.collect_aux_metrics,
                )
                if aux_loss is not None:
                    weighted_aux = self.aux_loss_weight * aux_loss
                    components["aux_weighted_loss"] = weighted_aux.detach()
                    if self.collect_aux_metrics:
                        recorded = {
                            key: float(value)
                            for key, value in aux_metrics.items()
                        }
                        recorded["weighted_loss"] = float(
                            weighted_aux.detach()
                        )
                        self.last_aux_metrics = recorded
                    loss = loss + weighted_aux
        if (
            self.bc_anchor_weight > 0.0
            and tensors.legal_mask is not None
            and tensors.step_aux is not None
            and tensors.step_aux.size(-1) >= 3
        ):
            teacher_values = tensors.step_aux[..., 2]
            teacher_labels = teacher_values.long().clamp(
                0, action_count - 1
            )
            position_mask = (
                T.arange(max_len, device=device).unsqueeze(0)
                < lengths_t.unsqueeze(1)
            )
            legal_mask = tensors.legal_mask
            label_legal = legal_mask.gather(
                -1, teacher_labels.unsqueeze(-1)
            ).squeeze(-1)
            teacher_valid = (
                (teacher_values >= 0.0) & position_mask & label_legal
            )
            if bool(teacher_valid.any()):
                masked_logits = q_values.float().masked_fill(
                    ~legal_mask, -1e9
                )
                log_probs = T.log_softmax(masked_logits, dim=-1)
                nll = -log_probs.gather(
                    -1, teacher_labels.unsqueeze(-1)
                ).squeeze(-1)
                weights = teacher_valid.float()
                bc_loss = (nll * weights).sum() / weights.sum().clamp_min(
                    1.0
                )
                weighted_bc = self.bc_anchor_weight * bc_loss
                components["bc_loss"] = bc_loss.detach()
                components["bc_weighted_loss"] = weighted_bc.detach()
                loss = loss + weighted_bc
        if self.collect_loss_metrics:
            self.last_loss_metrics = {
                key: float(value) for key, value in components.items()
            }
        return loss

    def compute_aux_loss(
        self,
        batch: list[list[Transition]],
    ) -> T.Tensor | None:
        if (
            not batch
            or not self.aux_card_task
            or self.aux_loss_weight <= 0.0
        ):
            return None
        prepared = self.sequence_preparer.prepare_batch(batch)
        sequences, _ = self.batch_store.deduplicate(prepared)
        tensors = self.batch_store.build(sequences)
        if (
            tensors.aux_card_slots is None
            or tensors.aux_card_unseen is None
        ):
            return None
        observations = tensors.observations
        actions = tensors.actions
        max_len = tensors.max_len
        model_actions = T.zeros_like(actions) if max_len == 1 else actions
        forward_nn = self.precision.forward_nn
        use_feedback = bool(
            getattr(forward_nn, "aux_feedback_experimental", False)
        )
        _, extras = forward_nn(
            observations,
            model_actions,
            return_extras=True,
            compute_aux_card=True,
            use_aux_feedback=use_feedback,
        )
        if "aux_card_logits" not in extras:
            return None
        card_slots, card_unseen = select_aux_targets(
            tensors.aux_card_slots,
            tensors.aux_card_unseen,
            extras.get("aux_card_positions"),
        )
        aux_loss, aux_metrics = card_distribution_loss(
            extras["aux_card_logits"],
            card_slots,
            card_unseen,
            known_weight=self.aux_known_loss_weight,
            compute_metrics=self.collect_aux_metrics,
        )
        if aux_loss is None:
            return None
        weighted_aux = self.aux_loss_weight * aux_loss
        if self.collect_aux_metrics:
            recorded = {
                key: float(value) for key, value in aux_metrics.items()
            }
            recorded["weighted_loss"] = float(weighted_aux.detach())
            self.last_aux_metrics = recorded
        if self.collect_loss_metrics:
            self.last_loss_metrics = dict(self.last_loss_metrics)
            self.last_loss_metrics["aux_weighted_loss"] = float(
                weighted_aux.detach()
            )
        return weighted_aux

    def apply_td_lambda(
        self,
        q_values: T.Tensor,
        target_current: T.Tensor,
        base_targets: T.Tensor,
        tensors,
        lengths_t: T.Tensor,
    ) -> T.Tensor:
        if (
            self.td_lambda <= 0.0
            or tensors.legal_mask is None
            or tensors.step_aux is None
        ):
            return base_targets
        with T.no_grad():
            legal_mask = tensors.legal_mask
            step_aux = tensors.step_aux
            online = q_values.detach().float()
            masked_online = online.masked_fill(
                ~legal_mask, float("-inf")
            )
            greedy = masked_online.argmax(dim=-1, keepdim=True)
            bootstrap = (
                target_current.detach()
                .float()
                .gather(-1, greedy)
                .squeeze(-1)
            )
            rewards = step_aux[..., 0].float()
            step_terminal = step_aux[..., 1] > 0.5
            values = base_targets.detach().float().clone()
            max_len = values.size(1)
            gamma = float(self.gamma)
            lam = float(self.td_lambda)
            for position in range(max_len - 2, -1, -1):
                active = (
                    (position < (lengths_t - 1))
                    & (~step_terminal[:, position])
                )
                next_terminal = step_terminal[:, position + 1]
                g_next = values[:, position + 1]
                mixed = T.where(
                    next_terminal,
                    g_next,
                    (1.0 - lam) * bootstrap[:, position + 1]
                    + lam * g_next,
                )
                candidate = rewards[:, position] + gamma * mixed
                values[:, position] = T.where(
                    active, candidate, values[:, position]
                )
        return values.to(dtype=base_targets.dtype)

    def _per_element_loss(
        self,
        q_values: T.Tensor,
        target_values: T.Tensor,
    ) -> T.Tensor:
        return self.loss_spec.per_element_loss(q_values, target_values)

    def _try_compiled_loss(
        self,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        next_legal_mask: T.Tensor,
        aux: T.Tensor,
        lengths: T.Tensor,
        slots: T.Tensor,
        target_cache: T.Tensor,
        full_mask: bool,
    ) -> T.Tensor | None:
        return self.compiled.try_loss(
            observations,
            actions,
            next_observations,
            next_actions,
            next_legal_mask,
            aux,
            lengths,
            slots,
            target_cache,
            full_mask,
        )

    def _fill_target_cache(
        self,
        sequences: list[dict],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        return self.batch_store.fill_target_cache(
            sequences, max_len, action_count, device
        )

    def _can_share_obs_embedding(self, forward_nn: DTQN) -> bool:
        return self.compiled.can_share_obs_embedding(forward_nn)

    def _forward_pair_shared_embedding(
        self,
        forward_nn: DTQN,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
    ) -> tuple[T.Tensor, T.Tensor]:
        return self.compiled.forward_pair_shared_embedding(
            forward_nn,
            observations,
            actions,
            next_observations,
            next_actions,
        )

    def _loss_forward_pair(
        self,
        forward_nn: DTQN,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        share_obs_embedding: bool,
    ) -> tuple[T.Tensor, T.Tensor]:
        return self.compiled.forward_pair(
            forward_nn,
            observations,
            actions,
            next_observations,
            next_actions,
            share_obs_embedding,
        )

    def _init_finite_ring(self) -> None:
        self.finite_guard._init_ring()

    def _check_finite_ring(self, wait_all: bool = False) -> None:
        self.finite_guard.check(wait_all)

    def _enqueue_finite_check(
        self, finite: T.Tensor, device: T.device
    ) -> None:
        self.finite_guard.enqueue(finite, device)

    def flush_finite_checks(self) -> None:
        self.updater.flush_finite_checks()

    def update_network(self, loss: T.Tensor) -> None:
        self.updater.update(loss)

    def train_one_turn(self, batch: list[list[Transition]]) -> float:
        loss = self.compute_loss(batch)
        self.update_network(loss)
        self.num_train_steps += 1
        if self.num_train_steps % self.target_update_frequency == 0:
            self.sync_target()
        result = float(loss.item())
        self.flush_finite_checks()
        return result

    def sync_target(self) -> None:
        if self.target_nn is not None:
            self.target_nn.load_state_dict(self.nn.state_dict())
        if self._window_enabled:
            self.window_provider.push()
        if self.target_nn is not None or self._window_enabled:
            self.batch_store.bump_target_version()

    def mask_actions(
        self,
        q_values: T.Tensor,
        legal_actions_per_sample: list[list[int]],
    ) -> T.Tensor:
        if q_values.ndim != 2:
            raise ValueError("q_values must have shape [batch, action_count]")
        mask_np = np.zeros(q_values.shape, dtype=bool)
        for row, legal_actions in enumerate(legal_actions_per_sample):
            if not legal_actions:
                continue
            mask_np[row, legal_actions] = True
        masks = T.as_tensor(mask_np, device=q_values.device)
        return q_values.masked_fill(~masks, float("-inf"))

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        T.save(self.nn.state_dict(), path)

    def load(self, path: str) -> None:
        self.nn.load_state_dict(T.load(path))
        self.precision.sync_from_master()

    def prepare_sequence(
        self,
        sequence: list[Transition] | dict,
        cache: bool = True,
        future: list[Transition] | None = None,
    ) -> dict:
        return self.sequence_preparer.prepare_sequence(
            sequence, cache=cache, future=future
        )

    def _prepare_sequences(self, batch) -> list[dict]:
        return [self.prepare_sequence(sequence) for sequence in batch]

    def _slots_to_device(self, values) -> T.Tensor:
        return self.batch_store._slots_to_device(values)

    def _stage_pending(
        self,
        pending: list[dict],
        obs_shape: tuple[int, ...],
        action_count: int,
        stored_len: int,
        device: T.device,
    ) -> T.Tensor:
        return self.batch_store._stage_pending(
            pending, obs_shape, action_count, stored_len, device
        )

    def _build_compact_batch(self, sequences: list[dict]):
        return self.batch_store._build_compact_batch(sequences)

    def _target_next_q_selected(
        self,
        sequences: list[dict],
        next_actions_argmax: T.Tensor,
        max_len: int,
        action_count: int,
        device: T.device,
        slots: T.Tensor | None = None,
    ) -> T.Tensor:
        return self.batch_store.target_next_q_selected(
            sequences,
            next_actions_argmax,
            max_len,
            action_count,
            device,
            slots,
        )

    def _target_next_q(
        self,
        sequences: list[dict],
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        max_len: int,
        device: T.device,
    ) -> T.Tensor:
        return self.batch_store.target_next_q(
            sequences,
            next_observations,
            next_actions,
            max_len,
            device,
        )

    def _build_batch_cached(
        self,
        sequences: list[dict],
    ) -> tuple[T.Tensor, T.Tensor, list[int]]:
        return self.batch_store._build_batch_cached(sequences)

    def _build_next_batch_cached(
        self,
        sequences: list[dict],
    ) -> tuple[T.Tensor, T.Tensor]:
        return self.batch_store._build_next_batch_cached(sequences)

    def _build_next_legal_mask_cached(
        self,
        sequences: list[dict],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        return self.batch_store._build_next_legal_mask_cached(
            sequences, max_len, action_count, device
        )

    def _build_batch(
        self,
        sequences: list[list[Transition]],
    ) -> tuple[T.Tensor, T.Tensor, list[int]]:
        return self.batch_store._build_batch(sequences)

    def _build_next_batch(
        self,
        sequences: list[list[Transition]],
    ) -> tuple[T.Tensor, T.Tensor]:
        return self.batch_store._build_next_batch(sequences)

    def _build_next_legal_mask(
        self,
        sequences: list[list[Transition]],
        max_len: int,
        action_count: int,
        device: T.device,
    ) -> T.Tensor:
        return self.batch_store._build_next_legal_mask(
            sequences, max_len, action_count, device
        )
