from .normal_q_learning import QNetwork, resolve_device
from .representations import ObservationEmbeddingRepresentation, ActionEmbeddingRepresentation
from .position_encodings import PosEnum, PositionEncoding
from .gates import GRUGate, ResGate
from .transformer import TransformerLayer, TransformerIdentityLayer
from .qualing_q_learning import DualingQNetwork
from .deep_transformer_q_learning import DTQN
