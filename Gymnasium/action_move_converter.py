from Klassen import DestinationType, Move, OriginType
from Klassen.move import (
    _PLAYER_0_0_MOVE,
    _PLAYER_0_1_MOVE,
    _PLAYER_2_2_MOVE,
    _PLAYER_TABLEAU_MOVES,
    _PLAYER_FOUNDATION_MOVES,
    _PLAYER_OPPONENT_MOVES,
    _TABLEAU_TABLEAU_MOVES,
    _TABLEAU_FOUNDATION_MOVES,
    _TABLEAU_OPPONENT_MOVES,
    _KRIPS_CALL_MOVE,
    _KRIPS_SKIP_MOVE,
)


def _build_actions() -> list[Move]:
    moves: list[Move] = [_PLAYER_0_0_MOVE, _PLAYER_0_1_MOVE, _PLAYER_2_2_MOVE]
    for origin in range(3):
        tableau_row = _PLAYER_TABLEAU_MOVES[origin]
        foundation_row = _PLAYER_FOUNDATION_MOVES[origin]
        for destination in range(8):
            moves.append(tableau_row[destination])
            moves.append(foundation_row[destination])
        moves.append(_PLAYER_OPPONENT_MOVES[origin])
    for origin in range(8):
        tableau_row = _TABLEAU_TABLEAU_MOVES[origin]
        foundation_row = _TABLEAU_FOUNDATION_MOVES[origin]
        for destination in range(8):
            if destination != origin:
                moves.append(tableau_row[destination])
            moves.append(foundation_row[destination])
        moves.append(_TABLEAU_OPPONENT_MOVES[origin])
    moves.append(_KRIPS_CALL_MOVE)
    moves.append(_KRIPS_SKIP_MOVE)
    return moves


_ACTION_LIST: list[Move] = _build_actions()
_ACTION_TO_MOVE: dict[int, Move] = {index: move for index, move in enumerate(_ACTION_LIST)}
_MOVE_TO_ACTION: dict[Move, int] = {move: index for index, move in enumerate(_ACTION_LIST)}
for _index, _move in enumerate(_ACTION_LIST):
    _move._action_index = _index


class ActionMoveConverter:

    def __init__(self):
        self.action_list: list[Move] = list(_ACTION_LIST)
        self.action_count: int = len(self.action_list)
        self.action_to_move: dict[int, Move] = _ACTION_TO_MOVE
        self.move_to_action: dict[Move, int] = _MOVE_TO_ACTION
        self._groups_cache_ref = None
        self._groups_cache_actions: list[int] = []
        self.krips_actions: tuple[int, ...] = (
            _KRIPS_CALL_MOVE._action_index,
            _KRIPS_SKIP_MOVE._action_index,
        )


    def convert_action_to_move(self, action: int) -> Move:
        if not 0 <= action < self.action_count:
            raise ValueError("No Action")
        return self.action_list[action]
    def convert_move_to_action(self, move: Move) -> int:
        action = move._action_index
        if action >= 0:
            return action
        action = self.move_to_action.get(move)
        if action is None:
            raise ValueError("No Move}")
        return action

    def convert_multiple_moves_to_actions(self,list_moves:list[Move])->list[int]:
        if not list_moves:
            return []
        mapping = self.move_to_action
        actions = []
        for move in list_moves:
            action = move._action_index
            if action < 0:
                action = mapping.get(move)
                if action is None:
                    raise ValueError("No Move}")
            actions.append(action)
        return actions
    def convert_groups_to_actions(self, groups) -> list[int]:
        if groups is self._groups_cache_ref:
            return list(self._groups_cache_actions)
        actions = self.convert_multiple_moves_to_actions(groups[4])
        self._groups_cache_ref = groups
        self._groups_cache_actions = actions
        return list(actions)
    def convert_multiple_actions_to_moves(self, list_actions:list[int])->list[Move]:
        if not list_actions:
            return []
        count = self.action_count
        action_list = self.action_list
        moves = []
        for action in list_actions:
            if not 0 <= action < count:
                raise ValueError("No Action")
            moves.append(action_list[action])
        return moves
    def build_action_list(self) -> list[Move]:
        return list(_ACTION_LIST)

