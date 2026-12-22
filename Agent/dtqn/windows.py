import copy
from collections import deque

import torch as T


class WindowedTargetProvider:
    def __init__(
        self,
        nn,
        window_size: int = 0,
        deep_window_size: int = 0,
        deep_window_noise_std: float = 0.05,
        deep_window_passes: int = 5,
        deep_window_probe_batch: int = 64,
        deep_window_uncertainty: bool = True,
    ) -> None:
        self.nn = nn
        self.window_size = max(0, int(window_size))
        self.deep_window_size = max(0, int(deep_window_size))
        self.deep_window_noise_std = float(deep_window_noise_std)
        self.deep_window_passes = max(0, int(deep_window_passes))
        self.deep_window_probe_batch = int(deep_window_probe_batch)
        self.deep_window_uncertainty = bool(deep_window_uncertainty)
        capacity = max(self.window_size, self.deep_window_size)
        self.snapshots: deque = deque(maxlen=capacity if capacity > 0 else None)
        self.enabled: bool = capacity > 0

    def _snapshot(self):
        clone = copy.deepcopy(self.nn)
        clone.eval()
        clone.requires_grad_(False)
        for parameter in clone.parameters():
            parameter.requires_grad_(False)
        return clone

    def push(self, nn=None) -> None:
        if not self.enabled:
            return
        source = self.nn if nn is None else nn
        if source is not self.nn:
            clone = copy.deepcopy(source)
            clone.eval()
            clone.requires_grad_(False)
        else:
            clone = self._snapshot()
        self.snapshots.append(clone)

    def _active_snapshots(self) -> list:
        if not self.snapshots:
            self.push()
        if self.deep_window_size > 0 and self.deep_window_passes > 0:
            count = self.deep_window_size
        else:
            count = self.window_size if self.window_size > 0 else self.deep_window_size
        count = min(count, len(self.snapshots))
        return list(self.snapshots)[-count:]

    def _uncertainty_weights(
        self,
        nets: list,
        observations: T.Tensor,
        actions: T.Tensor,
        action_count: int,
    ) -> T.Tensor:
        batch = observations.size(0)
        length = observations.size(1)
        device = observations.device
        uncertainty = T.empty(
            (len(nets), batch, length), dtype=T.float32, device=device
        )
        chunk = self.deep_window_probe_batch
        if chunk <= 0:
            chunk = batch
        for net_index, net in enumerate(nets):
            for start in range(0, batch, chunk):
                end = min(batch, start + chunk)
                obs_chunk = observations[start:end]
                act_chunk = actions[start:end]
                ones = T.ones(
                    (end - start, length, 1), dtype=T.float32, device=device
                )
                counts = T.zeros(
                    (end - start, length, action_count),
                    dtype=T.float32,
                    device=device,
                )
                for _ in range(self.deep_window_passes):
                    noisy_q = net(
                        obs_chunk,
                        act_chunk,
                        noise_std=self.deep_window_noise_std,
                    )
                    argmax = noisy_q.argmax(dim=-1).unsqueeze(-1)
                    counts.scatter_add_(-1, argmax, ones)
                p_max = counts.max(dim=-1).values / float(
                    self.deep_window_passes
                )
                uncertainty[net_index, start:end] = p_max
        return T.softmax(uncertainty, dim=0)

    @T.no_grad()
    def evaluate(
        self,
        observations: T.Tensor,
        actions: T.Tensor,
    ) -> T.Tensor:
        nets = self._active_snapshots()
        values = [net(observations, actions) for net in nets]
        output_dtype = values[0].dtype
        stacked = T.stack([value.float() for value in values], dim=0)
        use_deep = self.deep_window_size > 0 and self.deep_window_passes > 0
        if use_deep and self.deep_window_uncertainty:
            action_count = values[0].size(-1)
            weights = self._uncertainty_weights(
                nets, observations, actions, action_count
            )
            weighted = (stacked * weights.unsqueeze(-1)).sum(dim=0)
        else:
            weighted = stacked.mean(dim=0)
        return weighted.to(output_dtype)
