import os

import torch as T
import torch.nn as nn
import torch.optim as optim


def resolve_device(device: str) -> T.device:
    if device == "auto":
        if T.cuda.is_available():
            return T.device("cuda:0")
        if hasattr(T, "xpu") and T.xpu.is_available():
            return T.device("xpu:0")
        return T.device("cpu")
    return T.device(device)


class QNetwork(nn.Module):
    def __init__(
        self,
        learning_rate: float,
        savestate_file_name: str,
        savestate_dir: str,
        input_size: int,
        hidden_sizes: list[int],
        output_size: int,
        device: str = "auto",
    ):
        super().__init__()
        self.savestate_dir: str = savestate_dir
        self.savestate_file: str = os.path.join(self.savestate_dir, savestate_file_name)
        self.learning_rate: float = learning_rate

        layers: list[nn.Module] = []
        previous_size: int = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(previous_size, hidden_size))
            layers.append(nn.ReLU())
            previous_size = hidden_size
        layers.append(nn.Linear(previous_size, output_size))
        self.layers: nn.Sequential = nn.Sequential(*layers)

        self.optimizer: optim.Adam = optim.Adam(self.parameters(), lr=self.learning_rate)
        self.device: T.device = resolve_device(device)
        self.to(self.device)

    def forward(self, states: T.Tensor) -> T.Tensor:
        return self.layers(states.to(self.device))

    def save_savestate(self) -> None:
        print('... saving model ...')
        os.makedirs(self.savestate_dir, exist_ok=True)
        T.save(self.state_dict(), self.savestate_file)

    def load_savestate(self) -> None:
        print('... loading model ...')
        if os.path.getsize(self.savestate_file) == 0:
            raise FileNotFoundError(self.savestate_file)
        self.load_state_dict(T.load(self.savestate_file))
