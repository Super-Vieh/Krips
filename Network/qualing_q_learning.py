import os

import torch as T
import torch.nn as nn
import torch.optim as optim

from Network import resolve_device


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.02)
        if module.bias is not None:
            module.bias.data.zero_()


class DualingQNetwork(nn.Module):
    def __init__(
        self,
        learning_rate: float,
        savestate_file_name: str,
        savestate_dir: str,
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        value_head_sizes: list[int] | None = None,
        advantage_hidden_size: int = 256,
        device: str = "auto",
    ):
        super().__init__()
        self.savestate_dir: str = savestate_dir
        self.savestate_file: str = os.path.join(self.savestate_dir, savestate_file_name)
        self.learning_rate: float = learning_rate

        trunk: list[nn.Module] = []
        previous_size: int = input_size
        for hidden_size in hidden_sizes:
            trunk.append(nn.Linear(previous_size, hidden_size))
            trunk.append(nn.ReLU())
            previous_size = hidden_size
        self.trunk: nn.Sequential = nn.Sequential(*trunk)

        if value_head_sizes is None:
            value_head_sizes = [256, 64]
        value_layers: list[nn.Module] = []
        previous_size = hidden_sizes[-1] if hidden_sizes else input_size
        for head_size in value_head_sizes:
            value_layers.append(nn.Linear(previous_size, head_size))
            value_layers.append(nn.ReLU())
            previous_size = head_size
        value_layers.append(nn.Linear(previous_size, 1))
        self.value_head: nn.Sequential = nn.Sequential(*value_layers)

        self.advantage_head: nn.Sequential = nn.Sequential(
            nn.Linear(hidden_sizes[-1] if hidden_sizes else input_size, advantage_hidden_size),
            nn.ReLU(),
            nn.Linear(advantage_hidden_size, output_size),
        )

        self.apply(init_weights)
        self.optimizer: optim.Adam = optim.Adam(self.parameters(), lr=self.learning_rate)
        self.device: T.device = resolve_device(device)
        self.to(self.device)

    def forward(self, states: T.Tensor) -> tuple[T.Tensor, T.Tensor]:
        features: T.Tensor = self.trunk(states.to(self.device))
        return self.value_head(features), self.advantage_head(features)

    def combine_value_advantage(self, value: T.Tensor, advantage: T.Tensor) -> T.Tensor:
        # the q_values are the standart value v(s) and the advantage of an action (a)
        # the advantage is calculated by how good the pair values are compared to the average values
        # and the value is the value of the state so it is always present
        q_values: T.Tensor = value + advantage - advantage.mean(dim=-1, keepdim=True)
        return q_values

    def save_savestate(self) -> None:
        print('... saving model ...')
        os.makedirs(self.savestate_dir, exist_ok=True)
        T.save(self.state_dict(), self.savestate_file)

    def load_savestate(self) -> None:
        print('... loading model ...')
        if os.path.getsize(self.savestate_file) == 0:
            raise FileNotFoundError(self.savestate_file)
        self.load_state_dict(T.load(self.savestate_file))
