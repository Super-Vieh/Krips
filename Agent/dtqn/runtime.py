import copy

import torch as T


class PrecisionBridge:
    def __init__(self, nn, has_target: bool) -> None:
        self.nn = nn
        self._amp_nn = None
        self._amp_parameters: list[T.nn.Parameter] = []
        device = next(self.nn.parameters()).device
        amp_dtype = None
        if device.type == "xpu":
            amp_dtype = T.bfloat16 if has_target else T.float16
        elif (
            device.type == "cuda"
            and T.cuda.get_device_capability(device)[0] >= 8
        ):
            amp_dtype = T.bfloat16
        if amp_dtype is not None:
            self._amp_nn = copy.deepcopy(self.nn).to(
                dtype=amp_dtype, device=device
            )
            self._amp_nn.requires_grad_(has_target)
            self._amp_parameters = list(self._amp_nn.parameters())
        self._master_grad_buffers = (
            [
                T.empty_like(parameter) if parameter.requires_grad else None
                for parameter in self.nn.parameters()
            ]
            if self._amp_nn is not None
            else None
        )

    @property
    def amp_nn(self):
        return self._amp_nn

    @property
    def amp_parameters(self) -> list[T.nn.Parameter]:
        return self._amp_parameters

    @property
    def forward_nn(self):
        return self._amp_nn if self._amp_nn is not None else self.nn

    def clear_grads(self) -> None:
        if self._amp_nn is not None:
            for parameter in self._amp_parameters:
                parameter.grad = None

    def transfer_master_grads(self) -> None:
        if self._amp_nn is None:
            return
        parameters = list(self.nn.parameters())
        device = next(self.nn.parameters()).device
        if device.type == "cuda":
            copy_dst = []
            copy_src = []
            assignments = []
            for parameter, amp_parameter, buffer in zip(
                parameters,
                self._amp_parameters,
                self._master_grad_buffers,
            ):
                grad = amp_parameter.grad
                if grad is None:
                    continue
                if buffer is not None:
                    copy_dst.append(buffer)
                    copy_src.append(grad)
                    assignments.append((parameter, buffer))
                else:
                    assignments.append((parameter, grad.to(T.float32)))
                amp_parameter.grad = None
            if copy_dst:
                T._foreach_copy_(copy_dst, copy_src)
            for parameter, grad in assignments:
                parameter.grad = grad
            return
        for index, (parameter, amp_parameter) in enumerate(
            zip(parameters, self._amp_parameters)
        ):
            if amp_parameter.grad is None:
                continue
            buffer = self._master_grad_buffers[index]
            if buffer is not None:
                buffer.copy_(amp_parameter.grad)
                parameter.grad = buffer
            else:
                parameter.grad = amp_parameter.grad.to(T.float32)
            amp_parameter.grad = None

    def sync_after_step(self) -> None:
        if self._amp_nn is None:
            return
        with T.no_grad():
            device = next(self.nn.parameters()).device
            if device.type == "cuda":
                T._foreach_copy_(
                    self._amp_parameters, list(self.nn.parameters())
                )
                return
            for parameter, amp_parameter in zip(
                self.nn.parameters(), self._amp_parameters
            ):
                amp_parameter.copy_(parameter)

    def sync_from_master(self) -> None:
        if self._amp_nn is None:
            return
        with T.no_grad():
            device = next(self.nn.parameters()).device
            if device.type == "cuda":
                T._foreach_copy_(
                    self._amp_parameters, list(self.nn.parameters())
                )
                return
            for parameter, amp_parameter in zip(
                self.nn.parameters(), self._amp_parameters
            ):
                amp_parameter.copy_(parameter)


class AsyncFiniteGuard:
    def __init__(self) -> None:
        self._ring: list[dict] = []
        self._cursor: int = 0

    def _init_ring(self) -> None:
        ring = []
        for _ in range(8):
            pin = T.empty(1, dtype=T.bool, pin_memory=True)
            ring.append(
                {
                    "pin": pin,
                    "pin_np": pin.numpy(),
                    "event": None,
                    "pending": False,
                }
            )
        self._ring = ring
        self._cursor = 0

    def check(self, wait_all: bool = False) -> None:
        for entry in self._ring:
            if not entry["pending"]:
                continue
            event = entry["event"]
            if event is None:
                continue
            if wait_all:
                event.synchronize()
            elif not event.query():
                continue
            value = bool(entry["pin_np"][0])
            entry["pending"] = False
            if not value:
                raise RuntimeError("Non-finite gradient norm")

    def enqueue(self, finite: T.Tensor, device: T.device) -> None:
        if device.type not in ("xpu", "cuda"):
            if not bool(finite):
                raise RuntimeError("Non-finite gradient norm")
            return
        self.check()
        if not self._ring:
            self._init_ring()
        ring = self._ring
        entry = None
        for _ in range(len(ring)):
            candidate = ring[self._cursor % len(ring)]
            self._cursor += 1
            if not candidate["pending"]:
                entry = candidate
                break
        if entry is None:
            self.check(wait_all=True)
            entry = ring[self._cursor % len(ring)]
            self._cursor += 1
        entry["pin"].copy_(finite.reshape(1), non_blocking=True)
        event = entry["event"]
        if event is None:
            event = T.cuda.Event() if device.type == "cuda" else T.xpu.Event()
            entry["event"] = event
        if device.type == "cuda":
            event.record(T.cuda.current_stream(device))
        else:
            event.record(T.xpu.current_stream(device))
        entry["pending"] = True

    def flush(self) -> None:
        self.check(wait_all=True)


class GradientUpdater:
    def __init__(
        self,
        nn,
        optimizer: T.optim.Optimizer,
        precision: PrecisionBridge,
        gradient_clip_norm: float | None,
        finite_guard: AsyncFiniteGuard,
    ) -> None:
        self.nn = nn
        self.optimizer = optimizer
        self.precision = precision
        self.gradient_clip_norm = gradient_clip_norm
        self.finite_guard = finite_guard
        device = next(self.nn.parameters()).device
        self._clip_norm_tensor: T.Tensor | None = (
            None
            if gradient_clip_norm is None
            else T.tensor(gradient_clip_norm, dtype=T.float32, device=device)
        )

    def update(self, loss: T.Tensor | list[T.Tensor]) -> None:
        losses = list(loss) if isinstance(loss, (list, tuple)) else [loss]
        losses = [item for item in losses if item is not None]
        self.finite_guard.check()
        self.optimizer.zero_grad(set_to_none=True)
        self.precision.clear_grads()
        for item in losses:
            item.backward()
        self.precision.transfer_master_grads()
        if self.gradient_clip_norm is not None:
            grads = [
                parameter.grad
                for parameter in self.nn.parameters()
                if parameter.grad is not None
            ]
            if grads:
                norms = T._foreach_norm(grads, 2.0)
                total_norm = T.linalg.vector_norm(T.stack(norms))
                self.finite_guard.enqueue(
                    T.isfinite(total_norm),
                    next(self.nn.parameters()).device,
                )
                clip_coef = T.clamp(
                    self._clip_norm_tensor / (total_norm + 1e-6),
                    max=1.0,
                )
                T._foreach_mul_(grads, clip_coef)
        self.optimizer.step()
        self.precision.sync_after_step()

    def flush_finite_checks(self) -> None:
        self.finite_guard.flush()
