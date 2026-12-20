from __future__ import annotations

from typing import TYPE_CHECKING

from .card import Card, CardValue, CardType
from .player import Player
from .board import Board
from .move import (
    Move,
    OriginType,
    DestinationType,
    _PLAYER_TABLEAU_MOVES,
    _PLAYER_FOUNDATION_MOVES,
    _PLAYER_OPPONENT_MOVES,
    _TABLEAU_TABLEAU_MOVES,
    _TABLEAU_FOUNDATION_MOVES,
    _TABLEAU_OPPONENT_MOVES,
    _PLAYER_0_0_MOVE,
    _PLAYER_0_1_MOVE,
    _PLAYER_2_2_MOVE,
    _KRIPS_CALL_MOVE,
    _KRIPS_SKIP_MOVE,
)
_SLOT_BITS = tuple(tuple(i for i in range(8) if mask & (1 << i)) for mask in range(256))
_PLAYER_TABLEAU_BY_MASK = tuple(
    tuple(tuple(row[slot] for slot in slots) for slots in _SLOT_BITS)
    for row in _PLAYER_TABLEAU_MOVES
)
_PLAYER_FOUNDATION_BY_MASK = tuple(
    tuple(tuple(row[slot] for slot in slots) for slots in _SLOT_BITS)
    for row in _PLAYER_FOUNDATION_MOVES
)
_TABLEAU_TABLEAU_BY_MASK = tuple(
    tuple(tuple(row[slot] for slot in slots) for slots in _SLOT_BITS)
    for row in _TABLEAU_TABLEAU_MOVES
)
_TABLEAU_FOUNDATION_BY_MASK = tuple(
    tuple(tuple(row[slot] for slot in slots) for slots in _SLOT_BITS)
    for row in _TABLEAU_FOUNDATION_MOVES
)
class Rules:
    def __init__(self,game):
        self.game = game
        self._legal_cache_key = None
        self._legal_cache = None

    @property
    def current_player(self)->Player:
        return self.game.current_player
    @property
    def opposing_player(self)->Player:
        return self.game.current_player.opponent

    def _state_key(self):
        game = self.game
        player = game.current_player
        board = game.board
        stock = player.player_stock
        waste = player.player_waste
        reserve = player.player_reserve
        stock_top = stock[-1] if stock else None
        waste_top = waste[-1] if waste else None
        reserve_top = reserve[-1] if reserve else None
        parts = [
            id(stock_top) if stock_top is not None else 0,
            stock_top.is_face_up if stock_top is not None else False,
            id(waste_top) if waste_top is not None else 0,
            waste_top.is_face_up if waste_top is not None else False,
            id(reserve_top) if reserve_top is not None else 0,
            reserve_top.is_face_up if reserve_top is not None else False,
        ]
        append = parts.append
        piles = player.player_piles
        if piles[0] is not stock or piles[1] is not waste or piles[2] is not reserve:
            for pile in piles:
                if pile:
                    top = pile[-1]
                    append(id(top))
                    append(top.is_face_up)
                else:
                    append(0)
                    append(False)
        opponent = player.opponent
        if opponent is not None:
            opponent_waste = opponent.player_waste
            append(id(opponent_waste[-1]) if opponent_waste else 0)
        else:
            append(0)
        for pile in board.tableau:
            if pile:
                top = pile[-1]
                append(id(top))
                append(top.is_face_up)
            else:
                append(0)
                append(False)
        for pile in board.foundations:
            append(id(pile[-1]) if pile else 0)
        return tuple(parts)

    def _compute_groups(self):
        game = self.game
        player = game.current_player
        board = game.board
        tableau = board.tableau
        foundations = board.foundations

        stock = player.player_stock
        waste = player.player_waste
        reserve = player.player_reserve
        stock_nonempty = bool(stock)
        stock_face_up = stock_nonempty and stock[-1].is_face_up
        waste_nonempty = bool(waste)
        reserve_nonempty = bool(reserve)
        reserve_face_up = reserve_nonempty and reserve[-1].is_face_up

        player_origins = []
        if stock_face_up:
            player_origins.append(0)
        if (not stock_nonempty or not stock_face_up) and waste_nonempty:
            player_origins.append(1)
        if reserve_face_up:
            player_origins.append(2)
        if 0 in player_origins and 1 in player_origins:
            raise ValueError("Illegal Situaltion")

        tableau_origins = []
        tableau_masks = [0] * 28
        empty_tableau = 0
        for index, pile in enumerate(tableau):
            if pile:
                top = pile[-1]
                tableau_masks[(top._rank << 1) | top._color] |= 1 << index
                if top.is_face_up:
                    tableau_origins.append(index)
            else:
                empty_tableau |= 1 << index

        foundation_masks = [0] * 56
        empty_foundations = [0, 0, 0, 0]
        for slot, pile in enumerate(foundations):
            if pile:
                top = pile[-1]
                foundation_masks[(top._rank << 2) | top._suit] |= 1 << slot
            else:
                empty_foundations[slot >> 1] |= 1 << slot

        player_moves = []
        if stock_face_up or (not stock_nonempty and not waste_nonempty):
            player_moves.append(_PLAYER_0_1_MOVE)
        if stock_nonempty and not stock_face_up:
            player_moves.append(_PLAYER_0_0_MOVE)
        if reserve_nonempty and not reserve_face_up:
            player_moves.append(_PLAYER_2_2_MOVE)
        if not stock_nonempty and waste_nonempty:
            player_moves.append(_PLAYER_0_0_MOVE)

        opponent = player.opponent
        if opponent is not None:
            opponent_waste = opponent.player_waste
            if opponent_waste:
                opponent_top = opponent_waste[-1]
                opponent_code = (opponent_top._rank << 2) | opponent_top._suit
            else:
                opponent_code = -1
        else:
            opponent_code = -1

        tableau_moves = []
        foundation_moves = []
        opponent_moves = []
        player_piles = player.player_piles
        for origin_value in player_origins:
            pile = player_piles[origin_value]
            if not pile or not pile[-1].is_face_up:
                continue
            top = pile[-1]
            rank = top._rank
            suit = top._suit
            color = top._color
            expected_tableau = ((rank + 1) << 1) | (1 - color)
            mask = empty_tableau
            if expected_tableau < 28:
                mask |= tableau_masks[expected_tableau]
            tableau_moves.extend(_PLAYER_TABLEAU_BY_MASK[origin_value][mask])
            if rank == 1:
                foundation_mask = empty_foundations[suit]
            else:
                foundation_mask = foundation_masks[((rank - 1) << 2) | suit]
            foundation_moves.extend(_PLAYER_FOUNDATION_BY_MASK[origin_value][foundation_mask])
            if opponent_code == (((rank + 1) << 2) | suit) or opponent_code == (((rank - 1) << 2) | suit):
                opponent_moves.append(_PLAYER_OPPONENT_MOVES[origin_value])

        for origin_value in tableau_origins:
            top = tableau[origin_value][-1]
            rank = top._rank
            suit = top._suit
            color = top._color
            expected_tableau = ((rank + 1) << 1) | (1 - color)
            mask = empty_tableau
            if expected_tableau < 28:
                mask |= tableau_masks[expected_tableau]
            tableau_moves.extend(_TABLEAU_TABLEAU_BY_MASK[origin_value][mask])
            if rank == 1:
                foundation_mask = empty_foundations[suit]
            else:
                foundation_mask = foundation_masks[((rank - 1) << 2) | suit]
            foundation_moves.extend(_TABLEAU_FOUNDATION_BY_MASK[origin_value][foundation_mask])
            if opponent_code == (((rank + 1) << 2) | suit) or opponent_code == (((rank - 1) << 2) | suit):
                opponent_moves.append(_TABLEAU_OPPONENT_MOVES[origin_value])

        tableau_group = tuple(tableau_moves)
        player_group = tuple(player_moves)
        foundation_group = tuple(foundation_moves)
        opponent_group = tuple(opponent_moves)
        all_group = tableau_group + player_group + foundation_group + opponent_group
        return (tableau_group, player_group, foundation_group, opponent_group, all_group)

    def _get_groups(self):
        key = self._state_key()
        if key == self._legal_cache_key:
            return self._legal_cache
        groups = self._compute_groups()
        self._legal_cache_key = key
        self._legal_cache = groups
        return groups

    def get_all_legal_moves(self)->list[Move]:
        return list(self._get_groups()[4])

    def get_legal_moves_when_not_playing(self)->list[Move]:
        legal_moves :list[Move] = []
        legal_moves.append(_KRIPS_CALL_MOVE)#Krips


        legal_moves.append(_KRIPS_SKIP_MOVE)#Nothing
        return legal_moves

    def can_end_turn(self) -> bool:
        if self.current_player.player_stock and self.current_player.player_stock[-1].is_face_up== True:
            return True
        elif not self.current_player.player_stock and not self.current_player.player_waste:
            return True
        else:
            return False
    def possible_moves_to_tableau(self)->list[Move]:
        return list(self._get_groups()[0])
    def possible_moves_to_player(self)->list[Move]:
        return list(self._get_groups()[1])
    def possible_moves_to_foundation(self) -> list[Move]:
        return list(self._get_groups()[2])
    def possible_moves_to_opponent(self) -> list[Move]:
        return list(self._get_groups()[3])
    def possible_opponent_moves_from_origin(self,origin_type:OriginType, origin_value:int) -> list[Move]:
        move_list: list[Move] = []
        if origin_type == OriginType.PLAYER:
            source_pile: list[Card] = self.current_player.player_piles[origin_value]
        else:
            source_pile: list[Card] = self.game.board.tableau[origin_value]

        if not source_pile or not source_pile[-1].is_face_up:
            return move_list
        origin_card: Card = source_pile[-1]
        opponent_waste = self.opposing_player.player_waste
        if opponent_waste:
            top: Card = opponent_waste[-1]
            if (top._suit == origin_card._suit
                    and (top._rank == origin_card._rank + 1 or top._rank == origin_card._rank - 1)):
                if origin_type is OriginType.PLAYER:
                    maybe_move = _PLAYER_OPPONENT_MOVES[origin_value]
                elif origin_type is OriginType.TABLEAU:
                    maybe_move = _TABLEAU_OPPONENT_MOVES[origin_value]
                else:
                    maybe_move = Move(origin_type, origin_value, DestinationType.OPPONENT, 0)
                move_list.append(maybe_move)
        return move_list
    def possible_foundation_moves_from_origin(self,origin_type:OriginType, origin_value:int)->list[Move]:
        move_list: list[Move] = []
        if origin_type == OriginType.PLAYER:
            source_pile: list[Card] = self.current_player.player_piles[origin_value]
        else:
            source_pile: list[Card] = self.game.board.tableau[origin_value]

        if not source_pile or not source_pile[-1].is_face_up:
            return move_list
        origin_card: Card = source_pile[-1]
        rank = origin_card._rank
        suit = origin_card._suit
        is_player = origin_type is OriginType.PLAYER
        is_tableau = origin_type is OriginType.TABLEAU
        for slot in range(0, 8):
            target = self.game.board.foundations[slot]
            if not target:
                allowed = rank == 1 and suit == (slot >> 1)
            else:
                target_top = target[-1]
                allowed = target_top._rank + 1 == rank and target_top._suit == suit
            if allowed:
                if is_player:
                    move_list.append(_PLAYER_FOUNDATION_MOVES[origin_value][slot])
                elif is_tableau:
                    move_list.append(_TABLEAU_FOUNDATION_MOVES[origin_value][slot])
                else:
                    move_list.append(Move(origin_type, origin_value, DestinationType.FOUNDATION, slot))
        return move_list

    def possible_tableau_moves_from_origin(self,origin_type:OriginType, origin_value:int)->list[Move]:
        move_list:list[Move] = []
        if origin_type == OriginType.PLAYER:
            source_pile: list[Card] = self.current_player.player_piles[origin_value]
        else:
            source_pile: list[Card] = self.game.board.tableau[origin_value]

        if not source_pile or not source_pile[-1].is_face_up:
            return move_list
        origin_card: Card = source_pile[-1]
        rank = origin_card._rank
        color = origin_card._color
        tableau = self.game.board.tableau
        is_player = origin_type is OriginType.PLAYER
        is_tableau = origin_type is OriginType.TABLEAU
        for slot in range(0, 8):
            target = tableau[slot]
            if not target or (target[-1]._rank == rank + 1 and target[-1]._color != color):
                if is_player:
                    move_list.append(_PLAYER_TABLEAU_MOVES[origin_value][slot])
                elif is_tableau:
                    move_list.append(_TABLEAU_TABLEAU_MOVES[origin_value][slot])
                else:
                    move_list.append(Move(origin_type, origin_value, DestinationType.TABLEAU, slot))
        return move_list




    def can_play_on_tableau(self, card: Card, slot: int) -> bool:
        tableau: list[Card] = self.game.board.tableau[slot]
        if not tableau:
            return True  # leeres Tableau darf belegt werden
        top: Card = tableau[-1]
        return top._rank == card._rank + 1 and top._color != card._color
    def can_play_on_foundation(self, card: Card, slot: int) -> bool:
        foundation: list[Card] = self.game.board.foundations[slot]
        if not foundation :
            return card._rank == 1 and card._suit == (slot >> 1)
        top: Card = foundation[-1]
        return top._rank + 1 == card._rank and top._suit == card._suit

    def get_legal_tableau_origins_to_move_a_card(self):
        origin_value = []
        for index, pile in enumerate(self.game.board.tableau):
            if pile and pile[-1].is_face_up:
                origin_value.append(index)
        return origin_value

    def get_legal_player_origins_to_move_a_card(self)->list[int]:
        origin_value= []
        if self.current_player.player_stock and self.current_player.player_stock[-1].is_face_up== True:
            origin_value.append(0)
        if ((len(self.current_player.player_stock)==0 or self.current_player.player_stock[-1].is_face_up==False)
            and (len(self.current_player.player_waste)!=0)):
            origin_value.append(1)
        if self.current_player.player_reserve and self.current_player.player_reserve[-1].is_face_up== True:
            origin_value.append(2)
        if 0 in origin_value and 1 in origin_value:
            raise ValueError("Illegal Situaltion")
        return origin_value

    def could_be_krips(self):
        if self._get_groups()[2]:
            return True
        else:
            return False

    def move_is_krips(self,move:Move)->bool:
        return self._move_is_krips_with(move, self._get_groups()[2])

    def _move_is_krips_with(self, move: Move, possible_moves) -> bool:
        if (move.origin_type == OriginType.PLAYER
                and move.destination_type == DestinationType.PLAYER
                and move.origin_value == 0
                and move.destination_value == 1):
            return False
        if self.game.would_be_krips and possible_moves:
            tableau_exists = False
            for possible_move in possible_moves:
                if possible_move.origin_type == OriginType.TABLEAU: tableau_exists = True
            if move not in possible_moves:
                return True
            if move.origin_type == OriginType.PLAYER and tableau_exists:
                return True
        return False


    def player_has_no_cards(self, player: Player) -> bool:
        return not (player.player_waste or player.player_stock or player.player_reserve)

    def is_stalemate(self) -> bool:
        return self.game.stalemate_counter >= 100

    def has_game_ended(self) -> bool:
        return (self.player_has_no_cards(self.game.player1)
                or self.player_has_no_cards(self.game.player2)
                or self.is_stalemate())

    def conclude_game(self) -> None:
        if self.player_has_no_cards(self.game.player1):
            self.game.player1.set_won(True)
            self.game.is_running = False
            return None
        if self.player_has_no_cards(self.game.player2):
            self.game.player2.set_won(True)
            self.game.is_running = False
            return None
        if self.is_stalemate():
            if not self.game.player1.player_reserve and self.game.player2.player_reserve:
                self.game.player1.set_won(True)
            elif self.game.player1.player_reserve and not self.game.player2.player_reserve:
                self.game.player2.set_won(True)
            self.game.is_running = False
        return None
