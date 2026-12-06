from Klassen.move import DestinationType, Move, OriginType




class ActionMoveConverter:

    def __init__(self):
        self.action_list: list[Move] = self.build_action_list()
        self.action_count: int = len(self.action_list)
        self.action_to_move: dict[int, Move] = {index: move for index, move in enumerate(self.action_list)}
        self.move_to_action: dict[Move, int] = {move: index for index, move in enumerate(self.action_list)}


    def convert_action_to_move(self, action: int) -> Move:
        if not 0 <= action < self.action_count:
            raise ValueError("No Action")
        return self.action_to_move[action]
    def convert_move_to_action(self, move: Move) -> int:
        if move not in self.move_to_action:
            raise ValueError("No Move}")
        return self.move_to_action[move]

    def convert_multiple_moves_to_actions(self,list_moves:list[Move])->list[int]:
        if not list_moves:
            return []
        actions =[]
        for move in list_moves:
            actions.append(self.convert_move_to_action(move))
        return actions
    def convert_multiple_actions_to_moves(self, list_actions:list[int])->list[Move]:
        if not list_actions:
            return []
        moves = []
        for action in list_actions:
            moves.append(self.convert_action_to_move(action))
        return moves
    def build_action_list(self) -> list[Move]:
        moves: list[Move] = [
            Move(OriginType.PLAYER, 0, DestinationType.PLAYER, 0),
            Move(OriginType.PLAYER, 0, DestinationType.PLAYER, 1),
            Move(OriginType.PLAYER, 2, DestinationType.PLAYER, 2),
        ]
        for origin in range(3):
            for destination in range(8):
                moves.append(Move(OriginType.PLAYER, origin, DestinationType.TABLEAU, destination))
                moves.append(Move(OriginType.PLAYER, origin, DestinationType.FOUNDATION, destination))
            moves.append(Move(OriginType.PLAYER, origin, DestinationType.OPPONENT, 0))
        for origin in range(8):
            for destination in range(8):
                if destination != origin:
                    moves.append(Move(OriginType.TABLEAU, origin, DestinationType.TABLEAU, destination))
                moves.append(Move(OriginType.TABLEAU, origin, DestinationType.FOUNDATION, destination))
            moves.append(Move(OriginType.TABLEAU, origin, DestinationType.OPPONENT, 0))
        moves.append(Move(OriginType.KRIPS, 1, DestinationType.KRIPS, 1))
        moves.append(Move(OriginType.KRIPS, 0, DestinationType.KRIPS, 0))
        return moves

