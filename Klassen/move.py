
from enum import Enum

class OriginType(Enum):
    PLAYER= "player"
    TABLEAU = "tableau"
    KRIPS = "krips"


class DestinationType(Enum):
    PLAYER = "player"
    TABLEAU = "tableau"
    FOUNDATION = "foundation"
    KRIPS = "krips"
    OPPONENT = "opponent"



class Move:
    def __init__(self, origin: OriginType,origin_value:int, destination: DestinationType,destination_value:int):
        self.origin_type: OriginType = origin
        self.origin_value: int = origin_value
        self.destination_type: DestinationType = destination
        self.destination_value: int=destination_value
        self._hash: int = hash((origin, origin_value, destination, destination_value))
        self._action_index: int = -1

    def __eq__(self, other_move: object) -> bool:
        if self is other_move:
            return True
        if not isinstance(other_move, Move):
            return NotImplemented
        return (self.origin_type == other_move.origin_type
                and self.origin_value == other_move.origin_value
                and self.destination_type == other_move.destination_type
                and self.destination_value == other_move.destination_value)

    def __hash__(self) -> int:
        return self._hash


_PLAYER_TABLEAU_MOVES = [
    [Move(OriginType.PLAYER, origin, DestinationType.TABLEAU, destination) for destination in range(8)]
    for origin in range(3)
]
_PLAYER_FOUNDATION_MOVES = [
    [Move(OriginType.PLAYER, origin, DestinationType.FOUNDATION, destination) for destination in range(8)]
    for origin in range(3)
]
_PLAYER_OPPONENT_MOVES = [
    Move(OriginType.PLAYER, origin, DestinationType.OPPONENT, 0) for origin in range(3)
]
_TABLEAU_TABLEAU_MOVES = [
    [Move(OriginType.TABLEAU, origin, DestinationType.TABLEAU, destination) for destination in range(8)]
    for origin in range(8)
]
_TABLEAU_FOUNDATION_MOVES = [
    [Move(OriginType.TABLEAU, origin, DestinationType.FOUNDATION, destination) for destination in range(8)]
    for origin in range(8)
]
_TABLEAU_OPPONENT_MOVES = [
    Move(OriginType.TABLEAU, origin, DestinationType.OPPONENT, 0) for origin in range(8)
]
_PLAYER_0_0_MOVE = Move(OriginType.PLAYER, 0, DestinationType.PLAYER, 0)
_PLAYER_0_1_MOVE = Move(OriginType.PLAYER, 0, DestinationType.PLAYER, 1)
_PLAYER_2_2_MOVE = Move(OriginType.PLAYER, 2, DestinationType.PLAYER, 2)
_KRIPS_CALL_MOVE = Move(OriginType.KRIPS, 1, DestinationType.KRIPS, 1)
_KRIPS_SKIP_MOVE = Move(OriginType.KRIPS, 0, DestinationType.KRIPS, 0)
