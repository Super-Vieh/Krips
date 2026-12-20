from .recorder import Recorder
from .tensor_metric_board import TensorMetricBoard
from .game_engine_encoder import GameEngineEncoder
from .reward_engine import RewardEngine
from .configs import CONFIG


def __getattr__(name: str):
    if name == "AgentTrainer":
        from .agent_trainer import AgentTrainer
        return AgentTrainer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
