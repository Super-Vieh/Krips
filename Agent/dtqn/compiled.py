import os

import torch as T


class CompiledEngine:
    def __init__(self, nn, precision, loss_spec, gamma: float, n_steps: int) -> None:
        self.nn = nn
        self.precision = precision
        self.loss_spec = loss_spec
        self.gamma = gamma
        self.n_steps = n_steps
        self._compiled_forward_cache: dict[tuple[int, ...], object] = {}
        self._shape_call_counts: dict[tuple[int, ...], int] = {}
        self._compiled_loss_cache: dict[tuple[int, ...], object] = {}
        self._loss_call_counts: dict[tuple[int, ...], int] = {}
        self._compiled_extras_cache: dict[tuple[int, ...], object] = {}
        self._extras_call_counts: dict[tuple[int, ...], int] = {}
        self._extras_compiled_disabled: bool = False
        self._compiled_disabled: bool = False

    def _prepare_env(self) -> None:
        include = os.path.expanduser("~/.local/include")
        library = os.path.expanduser("~/.local/lib")
        if os.path.isdir(include) and "CPATH" not in os.environ:
            os.environ["CPATH"] = include
        if os.path.isdir(library) and "LIBRARY_PATH" not in os.environ:
            os.environ["LIBRARY_PATH"] = library

    def can_share_obs_embedding(self, forward_nn) -> bool:
        obs_embedding = getattr(forward_nn, "obs_embedding", None)
        linear = getattr(obs_embedding, "observation_embedding", None)
        return (
            hasattr(forward_nn, "encode_observations")
            and not getattr(forward_nn, "discrete", True)
            and getattr(forward_nn, "bag_size", 0) == 0
            and isinstance(linear, T.nn.Linear)
            and linear.bias is not None
        )

    def forward_pair_shared_embedding(
        self,
        forward_nn,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
    ) -> tuple[T.Tensor, T.Tensor]:
        obs_embed = forward_nn.encode_observations(observations)
        with T.no_grad():
            obs_bias = forward_nn.obs_embedding.observation_embedding.bias
            seq_len = obs_embed.size(1)
            shift = self.n_steps
            if shift < seq_len:
                next_obs_embed = T.cat(
                    (
                        obs_embed[:, shift:],
                        obs_bias.view(1, 1, -1).expand(
                            observations.size(0), shift, -1
                        ),
                    ),
                    dim=1,
                )
            else:
                next_obs_embed = obs_bias.view(1, 1, -1).expand(
                    observations.size(0), seq_len, -1
                )
        q_values = forward_nn(
            observations, actions, precomputed_obs_embedding=obs_embed
        )
        with T.no_grad():
            online_next_q = forward_nn(
                next_observations,
                next_actions,
                precomputed_obs_embedding=next_obs_embed,
            )
        return q_values, online_next_q

    def forward_pair(
        self,
        forward_nn,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        share_obs_embedding: bool,
    ) -> tuple[T.Tensor, T.Tensor]:
        amp = self.precision.amp_nn
        pair_device = next(self.nn.parameters()).device
        if getattr(forward_nn, "use_attention_entropy", False) or getattr(
            forward_nn, "aux_card_task", False
        ):
            return self.forward_pair_with_extras(
                forward_nn,
                observations,
                actions,
                next_observations,
                next_actions,
            )[:2]
        if (amp is None and pair_device.type != "cuda") or self._compiled_disabled:
            if share_obs_embedding and self.can_share_obs_embedding(forward_nn):
                return self.forward_pair_shared_embedding(
                    forward_nn,
                    observations,
                    actions,
                    next_observations,
                    next_actions,
                )
            q_values = forward_nn(observations, actions)
            with T.no_grad():
                online_next_q = forward_nn(next_observations, next_actions)
            return q_values, online_next_q
        use_shared_key = int(
            share_obs_embedding and self.can_share_obs_embedding(forward_nn)
        )
        key = (observations.shape[0], observations.shape[1], use_shared_key)
        entry = self._compiled_forward_cache.get(key)
        if entry is None:
            count = self._shape_call_counts.get(key, 0) + 1
            self._shape_call_counts[key] = count
            if count >= 64 and len(self._compiled_forward_cache) < 4:
                try:
                    self._prepare_env()
                    net = self.precision.forward_nn
                    use_shared_obs = bool(use_shared_key)
                    shift = self.n_steps

                    def pair_function(obs, acts, next_obs, next_acts):
                        if use_shared_obs:
                            obs_embed = net.encode_observations(obs)
                            with T.no_grad():
                                obs_bias = (
                                    net.obs_embedding.observation_embedding.bias
                                )
                                seq_len = obs.size(1)
                                if shift < seq_len:
                                    next_obs_embed = T.cat(
                                        (
                                            obs_embed[:, shift:],
                                            obs_bias.view(1, 1, -1).expand(
                                                obs.size(0), shift, -1
                                            ),
                                        ),
                                        dim=1,
                                    )
                                else:
                                    next_obs_embed = obs_bias.view(
                                        1, 1, -1
                                    ).expand(obs.size(0), seq_len, -1)
                            q = net(obs, acts, precomputed_obs_embedding=obs_embed)
                            with T.no_grad():
                                next_q = net(
                                    next_obs,
                                    next_acts,
                                    precomputed_obs_embedding=next_obs_embed,
                                )
                            return q, next_q
                        q = net(obs, acts)
                        with T.no_grad():
                            next_q = net(next_obs, next_acts)
                        return q, next_q

                    entry = T.compile(pair_function, dynamic=False)
                except Exception:
                    entry = False
                    self._compiled_disabled = True
                self._compiled_forward_cache[key] = entry
            else:
                entry = False
        if entry:
            try:
                return entry(
                    observations,
                    actions,
                    next_observations,
                    next_actions,
                )
            except Exception:
                self._compiled_forward_cache[key] = False
                self._compiled_disabled = True
        if use_shared_key and self.can_share_obs_embedding(forward_nn):
            return self.forward_pair_shared_embedding(
                forward_nn,
                observations,
                actions,
                next_observations,
                next_actions,
            )
        q_values = forward_nn(observations, actions)
        with T.no_grad():
            online_next_q = forward_nn(next_observations, next_actions)
        return q_values, online_next_q

    def _compile_extras_function(
        self,
        forward_nn,
        share: bool,
        use_entropy: bool,
        use_aux: bool,
    ):
        net = forward_nn
        shift = self.n_steps

        def extras_function(obs, acts, next_obs, next_acts):
            if share:
                obs_embed = net.encode_observations(obs)
                with T.no_grad():
                    obs_bias = (
                        net.obs_embedding.observation_embedding.bias
                    )
                    seq_len = obs.size(1)
                    if shift < seq_len:
                        next_obs_embed = T.cat(
                            (
                                obs_embed[:, shift:],
                                obs_bias.view(1, 1, -1).expand(
                                    obs.size(0), shift, -1
                                ),
                            ),
                            dim=1,
                        )
                    else:
                        next_obs_embed = obs_bias.view(
                            1, 1, -1
                        ).expand(obs.size(0), seq_len, -1)
                q_values, extras = net(
                    obs,
                    acts,
                    precomputed_obs_embedding=obs_embed,
                    return_extras=True,
                    capture_attention=False,
                    compute_aux_card=False,
                )
                with T.no_grad():
                    online_next_q = net(
                        next_obs,
                        next_acts,
                        precomputed_obs_embedding=next_obs_embed,
                    )
            else:
                q_values, extras = net(
                    obs,
                    acts,
                    return_extras=True,
                    capture_attention=False,
                    compute_aux_card=False,
                )
                with T.no_grad():
                    online_next_q = net(next_obs, next_acts)
            entropies = (
                tuple(extras["attention_entropies"])
                if use_entropy
                else ()
            )
            hidden_state = (
                extras["hidden_state"] if use_aux else q_values
            )
            return q_values, online_next_q, entropies, hidden_state

        return T.compile(extras_function, dynamic=False)

    def forward_pair_with_extras(
        self,
        forward_nn,
        observations: T.Tensor,
        actions: T.Tensor,
        next_observations: T.Tensor,
        next_actions: T.Tensor,
        valid_lengths: T.Tensor | None = None,
        capture_attention: bool = False,
        compute_aux_card: bool = True,
        share_obs_embedding: bool = True,
    ) -> tuple[T.Tensor, T.Tensor, dict]:
        share = share_obs_embedding and self.can_share_obs_embedding(forward_nn)
        use_entropy = bool(
            getattr(forward_nn, "use_attention_entropy", False)
        )
        use_aux = bool(getattr(forward_nn, "aux_card_task", False))
        compile_device = next(self.nn.parameters()).device
        if (
            (self.precision.amp_nn is not None or compile_device.type == "cuda")
            and not capture_attention
            and not self._extras_compiled_disabled
        ):
            key = (
                observations.shape[0],
                observations.shape[1],
                int(share),
                int(use_entropy),
                int(use_aux),
            )
            entry = self._compiled_extras_cache.get(key)
            if entry is None:
                count = self._extras_call_counts.get(key, 0) + 1
                self._extras_call_counts[key] = count
                if count >= 64 and len(self._compiled_extras_cache) < 4:
                    try:
                        self._prepare_env()
                        entry = self._compile_extras_function(
                            forward_nn, share, use_entropy, use_aux
                        )
                    except Exception:
                        entry = False
                        self._extras_compiled_disabled = True
                    self._compiled_extras_cache[key] = entry
                else:
                    entry = False
            if entry:
                try:
                    (
                        q_values,
                        online_next_q,
                        entropies,
                        hidden_state,
                    ) = entry(
                        observations,
                        actions,
                        next_observations,
                        next_actions,
                    )
                except Exception:
                    self._compiled_extras_cache[key] = False
                    self._extras_compiled_disabled = True
                else:
                    extras = {}
                    if entropies:
                        extras["attention_entropies"] = list(entropies)
                    if use_aux:
                        extras["hidden_state"] = hidden_state
                        if compute_aux_card:
                            positions = forward_nn.aux_card_position_indices(
                                hidden_state.size(1), hidden_state.device
                            )
                            selected = (
                                hidden_state
                                if positions is None
                                else hidden_state.index_select(1, positions)
                            )
                            logits = forward_nn.aux_card_head(selected)
                            extras["aux_card_logits"] = logits.view(
                                hidden_state.size(0),
                                selected.size(1),
                                forward_nn.aux_card_slot_count,
                                forward_nn.aux_card_types,
                            )
                            if positions is not None:
                                extras["aux_card_positions"] = positions
                    return q_values, online_next_q, extras
        if share:
            obs_embed = forward_nn.encode_observations(observations)
            with T.no_grad():
                obs_bias = forward_nn.obs_embedding.observation_embedding.bias
                seq_len = obs_embed.size(1)
                shift = self.n_steps
                if shift < seq_len:
                    next_obs_embed = T.cat(
                        (
                            obs_embed[:, shift:],
                            obs_bias.view(1, 1, -1).expand(
                                observations.size(0), shift, -1
                            ),
                        ),
                        dim=1,
                    )
                else:
                    next_obs_embed = obs_bias.view(1, 1, -1).expand(
                        observations.size(0), seq_len, -1
                    )
            q_values, extras = forward_nn(
                observations,
                actions,
                precomputed_obs_embedding=obs_embed,
                return_extras=True,
                capture_attention=capture_attention,
                valid_lengths=valid_lengths,
                compute_aux_card=compute_aux_card,
            )
            with T.no_grad():
                online_next_q = forward_nn(
                    next_observations,
                    next_actions,
                    precomputed_obs_embedding=next_obs_embed,
                )
            return q_values, online_next_q, extras
        q_values, extras = forward_nn(
            observations,
            actions,
            return_extras=True,
            capture_attention=capture_attention,
            valid_lengths=valid_lengths,
            compute_aux_card=compute_aux_card,
        )
        with T.no_grad():
            online_next_q = forward_nn(next_observations, next_actions)
        return q_values, online_next_q, extras

    def try_loss(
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
        if self._compiled_disabled:
            return None
        key = (
            observations.shape[0],
            observations.shape[1],
            target_cache.shape[0],
            target_cache.shape[1],
            target_cache.shape[2],
            int(full_mask),
            id(self.loss_spec),
        )
        entry = self._compiled_loss_cache.get(key)
        if entry is None:
            count = self._loss_call_counts.get(key, 0) + 1
            self._loss_call_counts[key] = count
            if count >= 64 and len(self._compiled_loss_cache) < 8:
                try:
                    self._prepare_env()
                    net = self.precision.forward_nn
                    loss_spec = self.loss_spec
                    gamma_n = self.gamma ** self.n_steps
                    shift = self.n_steps
                    master_dtype = self.nn.ffn[0].weight.dtype
                    action_count = self.nn.ffn[-1].out_features
                    use_shared_obs = self.can_share_obs_embedding(net)

                    use_full_mask = full_mask

                    def loss_function(
                        obs,
                        acts,
                        next_obs,
                        next_acts,
                        legal,
                        aux_t,
                        lengths_t,
                        slots_t,
                        cache,
                    ):
                        seq_len = obs.size(1)
                        if use_shared_obs:
                            obs_embed = net.encode_observations(obs)
                            with T.no_grad():
                                obs_bias = (
                                    net.obs_embedding.observation_embedding.bias
                                )
                                if shift < seq_len:
                                    next_obs_embed = T.cat(
                                        (
                                            obs_embed[:, shift:],
                                            obs_bias.view(1, 1, -1).expand(
                                                obs.size(0), shift, -1
                                            ),
                                        ),
                                        dim=1,
                                    )
                                else:
                                    next_obs_embed = obs_bias.view(1, 1, -1).expand(
                                        obs.size(0), seq_len, -1
                                    )
                            q_values = net(
                                obs, acts, precomputed_obs_embedding=obs_embed
                            )
                            with T.no_grad():
                                online_next_q = net(
                                    next_obs,
                                    next_acts,
                                    precomputed_obs_embedding=next_obs_embed,
                                )
                        else:
                            q_values = net(obs, acts)
                            with T.no_grad():
                                online_next_q = net(next_obs, next_acts)
                        q_selected = q_values.gather(-1, acts).squeeze(-1)
                        if q_selected.dtype != master_dtype:
                            q_selected = q_selected.to(master_dtype)
                        with T.no_grad():
                            argmax = loss_spec.select_next_actions(
                                online_next_q, legal
                            )
                            positions = T.arange(seq_len, device=obs.device)
                            flat = (
                                slots_t.unsqueeze(1)
                                * (cache.size(1) * action_count)
                                + positions.unsqueeze(0) * action_count
                                + argmax.squeeze(-1)
                            )
                            next_q = (
                                cache.view(-1)
                                .gather(0, flat.reshape(-1))
                                .view(obs.size(0), seq_len)
                            )
                            target_values, valid_mask = loss_spec.compute_targets(
                                next_q, legal, aux_t, master_dtype, gamma_n
                            )
                        loss_values = loss_spec.per_element_loss(
                            q_selected, target_values
                        )
                        return loss_spec.aggregate_loss(
                            loss_values,
                            valid_mask,
                            None,
                            use_full_mask,
                            seq_len,
                            masked=True,
                        )

                    entry = T.compile(loss_function, dynamic=False)
                except Exception:
                    entry = False
                    self._compiled_disabled = True
                self._compiled_loss_cache[key] = entry
            else:
                entry = False
        if entry:
            try:
                return entry(
                    observations,
                    actions,
                    next_observations,
                    next_actions,
                    next_legal_mask,
                    aux,
                    lengths,
                    slots,
                    target_cache,
                )
            except Exception:
                self._compiled_loss_cache[key] = False
                self._compiled_disabled = True
        return None
