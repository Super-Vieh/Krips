import os
import random

import numpy as np
import torch as T

from Klassen import DestinationType, OriginType
from Klassen.move import (
    _KRIPS_CALL_MOVE,
    _KRIPS_SKIP_MOVE,
    _PLAYER_0_0_MOVE,
    _PLAYER_0_1_MOVE,
    _PLAYER_2_2_MOVE,
)
from .action_move_converter import ActionMoveConverter

NUM_PILES = 22
MAX_CAP = 104
PILE_CAPS_LIST = [104, 104, 13, 104, 104, 13] + [13] * 16
PILE_OFFSETS_NP = np.cumsum([0] + PILE_CAPS_LIST[:-1]).astype(np.int64)
TOTAL_SLOTS = int(sum(PILE_CAPS_LIST))
FLAT_STRIDE = TOTAL_SLOTS + 1
SLOT_PILE_NP = np.concatenate([
    np.full(cap, pile_index, dtype=np.int64)
    for pile_index, cap in enumerate(PILE_CAPS_LIST)
])
SLOT_POS_NP = np.concatenate([
    np.arange(cap, dtype=np.int64) for cap in PILE_CAPS_LIST
])
NUM_CARDS = 104
CARD_TYPES = 52
OBS_DIM = 1176
STATE_DIM = 1176
KNOW_DIM = 0

_converter = ActionMoveConverter()
ACTION_COUNT = _converter.action_count
_ATTRIBUTES = []
for _move in _converter.action_list:
    if _move.origin_type is OriginType.PLAYER:
        _ok = 0
        _oi = _move.origin_value
    elif _move.origin_type is OriginType.TABLEAU:
        _ok = 1
        _oi = _move.origin_value
    else:
        _ok = 2
        _oi = _move.origin_value
    if _move.destination_type is DestinationType.PLAYER:
        _dk = 0
        _di = _move.destination_value
    elif _move.destination_type is DestinationType.TABLEAU:
        _dk = 1
        _di = _move.destination_value
    elif _move.destination_type is DestinationType.FOUNDATION:
        _dk = 2
        _di = _move.destination_value
    elif _move.destination_type is DestinationType.OPPONENT:
        _dk = 3
        _di = 0
    else:
        _dk = 4
        _di = _move.destination_value
    _ATTRIBUTES.append((_ok, _oi, _dk, _di))
_ACTION_INDEX = {}
for _idx, _attr in enumerate(_ATTRIBUTES):
    _ACTION_INDEX[_attr] = _idx
ORIGIN_KIND = [a[0] for a in _ATTRIBUTES]
ORIGIN_IDX = [a[1] for a in _ATTRIBUTES]
DEST_KIND = [a[2] for a in _ATTRIBUTES]
DEST_IDX = [a[3] for a in _ATTRIBUTES]
IDX_PLAYER_0_0 = _ACTION_INDEX[(0, 0, 0, 0)]
IDX_PLAYER_0_1 = _ACTION_INDEX[(0, 0, 0, 1)]
IDX_PLAYER_2_2 = _ACTION_INDEX[(0, 2, 0, 2)]
IDX_KRIPS_CALL = _KRIPS_CALL_MOVE._action_index
IDX_KRIPS_SKIP = _KRIPS_SKIP_MOVE._action_index
PLAYER_TAB_IDX = np.zeros((3, 8), dtype=np.int64)
PLAYER_FOUND_IDX = np.zeros((3, 8), dtype=np.int64)
PLAYER_OPP_IDX = np.zeros(3, dtype=np.int64)
for o in range(3):
    for d in range(8):
        PLAYER_TAB_IDX[o, d] = _ACTION_INDEX[(0, o, 1, d)]
        PLAYER_FOUND_IDX[o, d] = _ACTION_INDEX[(0, o, 2, d)]
    PLAYER_OPP_IDX[o] = _ACTION_INDEX[(0, o, 3, 0)]
TABLEAU_TAB_IDX = np.zeros((8, 8), dtype=np.int64)
TABLEAU_TAB_VALID = np.ones((8, 8), dtype=bool)
TABLEAU_FOUND_IDX = np.zeros((8, 8), dtype=np.int64)
TABLEAU_OPP_IDX = np.zeros(8, dtype=np.int64)
for o in range(8):
    for d in range(8):
        if d != o:
            TABLEAU_TAB_IDX[o, d] = _ACTION_INDEX[(1, o, 1, d)]
        else:
            TABLEAU_TAB_VALID[o, d] = False
            TABLEAU_TAB_IDX[o, d] = _ACTION_INDEX[(1, o, 2, d)]
        TABLEAU_FOUND_IDX[o, d] = _ACTION_INDEX[(1, o, 2, d)]
    TABLEAU_OPP_IDX[o] = _ACTION_INDEX[(1, o, 3, 0)]
FOUNDATION_ACTION_MASK = np.array([dk == 2 for dk in DEST_KIND], dtype=bool)
TABLEAU_ORIGIN_FOUNDATION_MASK = np.array(
    [ok == 1 and dk == 2 for ok, dk in zip(ORIGIN_KIND, DEST_KIND)], dtype=bool
)
CANDIDATE_TAB_IDX = np.concatenate(
    [PLAYER_TAB_IDX, TABLEAU_TAB_IDX], axis=0
)
CANDIDATE_FOUND_IDX = np.concatenate(
    [PLAYER_FOUND_IDX, TABLEAU_FOUND_IDX], axis=0
)
CANDIDATE_OPP_IDX = np.concatenate(
    [PLAYER_OPP_IDX, TABLEAU_OPP_IDX], axis=0
)
CANDIDATE_TAB_VALID = np.concatenate(
    [np.ones((3, 8), dtype=bool), TABLEAU_TAB_VALID], axis=0
)
ORIGIN_KIND_NP = np.asarray(ORIGIN_KIND, dtype=np.int64)
DEST_KIND_NP = np.asarray(DEST_KIND, dtype=np.int64)
ORIGIN_IDX_NP = np.asarray(ORIGIN_IDX, dtype=np.int64)
DEST_IDX_NP = np.asarray(DEST_IDX, dtype=np.int64)
OBS_BASE = np.array(
    [p * 52 if p < 6 else (312 + (p - 6) * 52 if p < 14 else 728 + (p - 14) * 52)
     for p in range(NUM_PILES)],
    dtype=np.int64,
)


SLOT_OBS_BASE_NP = OBS_BASE[SLOT_PILE_NP]


class VectorizedKripsEnv:
    def __init__(
        self,
        batch_size: int,
        device="cpu",
        max_episode_steps: int | None = None,
        reward_config: dict | None = None,
        seed: int | None = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self.device = T.device(device)
        self.max_episode_steps = max_episode_steps
        self.reward_config = dict(reward_config) if reward_config is not None else {
            "no_change_penalty": 0.0,
            "back_and_forth_penalty": 0.0,
            "card_to_middle_reward": 0.0,
            "card_player_to_board_reward": 0.0,
            "end_move_reward": 0.0,
            "new_space_reward": 0.0,
            "terminal_win": 1.0,
            "terminal_draw": -0.4,
        }
        self._no_change = float(self.reward_config.get("no_change_penalty", 0.0))
        self._back_forth = float(
            self.reward_config.get("back_and_forth_penalty", 0.0)
        )
        self._middle = float(self.reward_config.get("card_to_middle_reward", 0.0))
        self._player_board = float(
            self.reward_config.get("card_player_to_board_reward", 0.0)
        )
        self._end_move = float(self.reward_config.get("end_move_reward", 0.0))
        self._new_space = float(self.reward_config.get("new_space_reward", 0.0))
        self._zero_reward = not (
            self._no_change
            or self._back_forth
            or self._middle
            or self._player_board
            or self._end_move
            or self._new_space
        )
        self._generator = T.Generator(device=self.device)
        if seed is not None:
            self._generator.manual_seed(int(seed))
        self._slot_positions = T.arange(MAX_CAP, device=self.device)
        self._pile_positions = T.arange(22, device=self.device)
        self._pile_offsets = T.tensor(PILE_OFFSETS_NP, dtype=T.long, device=self.device)
        self._slot_pile = T.tensor(SLOT_PILE_NP, dtype=T.long, device=self.device)
        self._slot_pos = T.tensor(SLOT_POS_NP, dtype=T.long, device=self.device)
        self._slot_obs_base = T.tensor(SLOT_OBS_BASE_NP, dtype=T.long, device=self.device)
        self._action_origin_kind = T.tensor(
            ORIGIN_KIND_NP, dtype=T.long, device=self.device
        )
        self._action_origin_idx = T.tensor(
            ORIGIN_IDX_NP, dtype=T.long, device=self.device
        )
        self._action_dest_kind = T.tensor(
            DEST_KIND_NP, dtype=T.long, device=self.device
        )
        self._action_dest_idx = T.tensor(
            DEST_IDX_NP, dtype=T.long, device=self.device
        )
        self._foundation_action_mask = T.tensor(
            FOUNDATION_ACTION_MASK, dtype=T.bool, device=self.device
        )
        self._tableau_foundation_mask = T.tensor(
            TABLEAU_ORIGIN_FOUNDATION_MASK, dtype=T.bool, device=self.device
        )
        self._player_tab_idx = T.tensor(
            PLAYER_TAB_IDX, dtype=T.long, device=self.device
        )
        self._player_found_idx = T.tensor(
            PLAYER_FOUND_IDX, dtype=T.long, device=self.device
        )
        self._player_opp_idx = T.tensor(
            PLAYER_OPP_IDX, dtype=T.long, device=self.device
        )
        self._tableau_tab_idx = T.tensor(
            TABLEAU_TAB_IDX, dtype=T.long, device=self.device
        )
        self._tableau_tab_valid = T.tensor(
            TABLEAU_TAB_VALID, dtype=T.bool, device=self.device
        )
        self._tableau_found_idx = T.tensor(
            TABLEAU_FOUND_IDX, dtype=T.long, device=self.device
        )
        self._tableau_opp_idx = T.tensor(
            TABLEAU_OPP_IDX, dtype=T.long, device=self.device
        )
        self._obs_base = T.tensor(OBS_BASE, dtype=T.long, device=self.device)
        self._candidate_tab_idx = T.tensor(
            CANDIDATE_TAB_IDX, dtype=T.long, device=self.device
        )
        self._candidate_found_idx = T.tensor(
            CANDIDATE_FOUND_IDX, dtype=T.long, device=self.device
        )
        self._candidate_opp_idx = T.tensor(
            CANDIDATE_OPP_IDX, dtype=T.long, device=self.device
        )
        self._candidate_tab_valid = T.tensor(
            CANDIDATE_TAB_VALID, dtype=T.bool, device=self.device
        )
        self._tableau_piles = T.arange(6, 14, dtype=T.long, device=self.device)
        self._slot_suit = T.arange(8, dtype=T.long, device=self.device) >> 1
        self._compiled_step = None
        self._all_active = T.ones(
            self.batch_size, dtype=T.bool, device=self.device
        )
        self._belief_cache: dict[tuple[int, int], tuple[T.Tensor, T.Tensor, T.Tensor]] = {}
        self._initialize_buffers()

    def _initialize_buffers(self) -> None:
        b = self.batch_size
        d = self.device
        self.piles = T.full((b, FLAT_STRIDE), -1, dtype=T.int16, device=d)
        self.lengths = T.zeros((b, NUM_PILES), dtype=T.int16, device=d)
        self.face_up = T.zeros((b, NUM_CARDS), dtype=T.bool, device=d)
        self.turn = T.zeros(b, dtype=T.long, device=d)
        self.would_be_krips = T.zeros(b, dtype=T.bool, device=d)
        self.is_krips = T.zeros(b, dtype=T.bool, device=d)
        self.stalemate_counter = T.zeros(b, dtype=T.long, device=d)
        self.last_reserve = T.full((b, 2), -1, dtype=T.long, device=d)
        self.is_running = T.ones(b, dtype=T.bool, device=d)
        self.won1 = T.zeros(b, dtype=T.bool, device=d)
        self.won2 = T.zeros(b, dtype=T.bool, device=d)
        self.move_count = T.zeros(b, dtype=T.long, device=d)
        self.phase_off_turn = T.zeros(b, dtype=T.bool, device=d)
        self.history_len = T.ones(b, dtype=T.long, device=d)
        self.last_obs = T.zeros((b, OBS_DIM), dtype=T.int8, device=d)
        self.before_last_obs = T.zeros((b, OBS_DIM), dtype=T.int8, device=d)

    def _random_decks(self, count: int) -> tuple[T.Tensor, T.Tensor]:
        d1 = T.rand((count, 52), device=self.device, generator=self._generator)
        d2 = T.rand((count, 52), device=self.device, generator=self._generator)
        deck1 = T.argsort(d1, dim=1)
        deck2 = T.argsort(d2, dim=1) + 52
        return deck1, deck2

    def _seeded_decks(self, seeds) -> tuple[T.Tensor, T.Tensor]:
        first = []
        second = []
        for seed in seeds:
            rng = random.Random(int(seed))
            deck1 = list(range(52))
            deck2 = list(range(52))
            rng.shuffle(deck1)
            rng.shuffle(deck2)
            first.append(deck1)
            second.append([c + 52 for c in deck2])
        return (
            T.tensor(first, dtype=T.long, device=self.device),
            T.tensor(second, dtype=T.long, device=self.device),
        )

    def _tensor_decks(self, decks1, decks2) -> tuple[T.Tensor, T.Tensor]:
        deck1 = T.as_tensor(decks1, dtype=T.long, device=self.device)
        deck2 = T.as_tensor(decks2, dtype=T.long, device=self.device)
        if deck1.ndim == 1:
            deck1 = deck1.unsqueeze(0)
        if deck2.ndim == 1:
            deck2 = deck2.unsqueeze(0)
        return deck1, deck2

    def _state_from_decks(self, deck1: T.Tensor, deck2: T.Tensor):
        n = deck1.shape[0]
        d = self.device
        piles = T.full((n, FLAT_STRIDE), -1, dtype=T.int16, device=d)
        lengths = T.zeros((n, NUM_PILES), dtype=T.int16, device=d)
        face_up = T.zeros((n, NUM_CARDS), dtype=T.bool, device=d)
        rows = T.arange(n, device=d)
        offsets = self._pile_offsets
        for base, tab_base, deck in ((0, 6, deck1), (3, 10, deck2)):
            stock_off = int(PILE_OFFSETS_NP[base])
            piles[:, stock_off : stock_off + 35] = deck[:, :35].to(T.int16)
            lengths[:, base] = 35
            reserve = T.flip(deck[:, 39:52], dims=(1,)).to(T.int16)
            res_off = int(PILE_OFFSETS_NP[base + 2])
            piles[:, res_off : res_off + 13] = reserve
            lengths[:, base + 2] = 13
            face_up[rows, deck[:, 39]] = True
            for index in range(4):
                card = deck[:, 38 - index].to(T.int16)
                tab_off = int(PILE_OFFSETS_NP[tab_base + index])
                piles[:, tab_off] = card
                lengths[:, tab_base + index] = 1
                face_up[rows, deck[:, 38 - index]] = True
        ranks1 = (deck1[:, 39] % 52) % 13 + 1
        ranks2 = (deck2[:, 39] % 52) % 13 + 1
        p1_cond = ((ranks1 == 1) & (ranks2 != 1)) | (ranks1 > ranks2)
        p2_cond = ((ranks2 == 1) & (ranks1 != 1)) | (ranks1 < ranks2)
        turn = T.where(p1_cond, 0, T.where(p2_cond, 1, 0)).long()
        undecided = ~(p1_cond | p2_cond)
        for index in range(4):
            card1 = deck1[:, 38 - index] % 52
            card2 = deck2[:, 38 - index] % 52
            rank1 = card1 % 13 + 1
            rank2 = card2 % 13 + 1
            cond1 = undecided & (rank1 == 1) & (rank2 != 1)
            turn = T.where(cond1, 0, turn)
            decided = cond1
            cond2 = undecided & ~decided & (rank1 != 1) & (rank2 == 1)
            turn = T.where(cond2, 1, turn)
            decided = decided | cond2
            cond3 = undecided & ~decided & (rank1 > rank2)
            turn = T.where(cond3, 0, turn)
            cond4 = undecided & ~decided & ~cond3 & (rank1 < rank2)
            turn = T.where(cond4, 1, turn)
            undecided = undecided & ~(decided | cond3 | cond4)
        return piles, lengths, face_up, turn

    def _install_state(self, indices, piles, lengths, face_up, turn) -> None:
        self.piles[indices] = piles
        self.lengths[indices] = lengths
        self.face_up[indices] = face_up
        self.turn[indices] = turn
        count = indices.numel()
        self.would_be_krips[indices] = False
        self.is_krips[indices] = False
        self.stalemate_counter[indices] = 0
        self.last_reserve[indices] = -1
        self.is_running[indices] = True
        self.won1[indices] = False
        self.won2[indices] = False
        self.move_count[indices] = 0
        self.phase_off_turn[indices] = False
        self.history_len[indices] = 1

    def _finish_reset_index(self, indices) -> None:
        piles = self.piles[indices]
        lengths = self.lengths[indices]
        face_up = self.face_up[indices]
        turn = self.turn[indices]
        obs = self._encode_state(piles, lengths, face_up, turn)
        self.last_obs[indices] = obs
        self.before_last_obs[indices] = obs

    def reset(
        self,
        seeds=None,
        decks1=None,
        decks2=None,
        indices=None,
    ) -> T.Tensor:
        if decks1 is not None and decks2 is not None:
            deck1, deck2 = self._tensor_decks(decks1, decks2)
        elif seeds is not None:
            if isinstance(seeds, (int, np.integer)):
                seeds = [int(seeds)] * self.batch_size
            deck1, deck2 = self._seeded_decks(seeds)
        else:
            count = (
                self.batch_size
                if indices is None
                else int(indices.numel())
            )
            deck1, deck2 = self._random_decks(count)
        if indices is None:
            indices = T.arange(self.batch_size, dtype=T.long, device=self.device)
        piles, lengths, face_up, turn = self._state_from_decks(deck1, deck2)
        self._install_state(indices, piles, lengths, face_up, turn)
        self._finish_reset_index(indices)
        self._refresh_initial_krips(indices)
        return self.last_obs.clone()

    def _refresh_initial_krips(self, indices) -> None:
        legal, found, _ = self._compute_legal_normal()
        self.would_be_krips[indices] = found[indices]

    def _pile_info(self):
        lengths = self.lengths
        nonempty = lengths > 0
        last_index = (lengths.long() - 1).clamp_min(0)
        gather_index = self._pile_offsets.unsqueeze(0) + last_index
        top_ids = self.piles.gather(1, gather_index)
        clamped = top_ids.long().clamp(0, NUM_CARDS - 1)
        top_types = top_ids.long() % CARD_TYPES
        top_types = T.where(nonempty, top_types, T.zeros_like(top_types))
        face_up = self.face_up
        row_gather = clamped
        top_face = face_up.gather(1, row_gather) & nonempty
        top_suit = top_types // 13
        top_rank = top_types % 13 + 1
        top_color = top_suit & 1
        return (
            lengths,
            nonempty,
            top_ids.long(),
            top_types,
            top_face,
            top_rank,
            top_suit,
            top_color,
        )

    def _compute_legal_normal(self):
        (
            lengths,
            nonempty,
            top_ids,
            top_types,
            top_face,
            top_rank,
            top_suit,
            top_color,
        ) = self._pile_info()
        b = self.piles.shape[0]
        d = self.device
        rows = T.arange(b, device=d)
        turn = self.turn
        cur_base = turn * 3
        opp_base = (1 - turn) * 3
        stock_p = cur_base
        waste_p = cur_base + 1
        reserve_p = cur_base + 2
        opp_waste_p = opp_base + 1
        stock_len = lengths[rows, stock_p]
        waste_len = lengths[rows, waste_p]
        reserve_len = lengths[rows, reserve_p]
        stock_nonempty = stock_len > 0
        waste_nonempty = waste_len > 0
        reserve_nonempty = reserve_len > 0
        stock_face = top_face[rows, stock_p]
        waste_face = top_face[rows, waste_p]
        reserve_face = top_face[rows, reserve_p]
        player_active = T.stack(
            [
                stock_nonempty & stock_face,
                (~stock_nonempty | ~stock_face)
                & waste_nonempty
                & waste_face,
                reserve_nonempty & reserve_face,
            ],
            dim=1,
        )
        tableau_nonempty = nonempty[:, 6:14]
        tableau_face = top_face[:, 6:14]
        tableau_empty = ~tableau_nonempty
        tableau_rank = top_rank[:, 6:14]
        tableau_color = top_color[:, 6:14]
        found_nonempty = nonempty[:, 14:22]
        found_rank = top_rank[:, 14:22]
        found_suit = top_suit[:, 14:22]
        found_empty = ~found_nonempty
        tableau_piles = self._tableau_piles.unsqueeze(0).expand(b, 8)
        origin_piles = T.cat(
            [
                T.stack([stock_p, waste_p, reserve_p], dim=1),
                tableau_piles,
            ],
            dim=1,
        )
        rank = top_rank.gather(1, origin_piles)
        suit = top_suit.gather(1, origin_piles)
        color = top_color.gather(1, origin_piles)
        active = T.cat([player_active, tableau_nonempty & tableau_face], dim=1)
        tab_allowed = tableau_empty.unsqueeze(1) | (
            (tableau_rank.unsqueeze(1) == (rank.unsqueeze(2) + 1))
            & (tableau_color.unsqueeze(1) != color.unsqueeze(2))
        )
        tab_valid = (
            active.unsqueeze(2)
            & tab_allowed
            & self._candidate_tab_valid.unsqueeze(0)
        )
        slot_suit = self._slot_suit.view(1, 8)
        empty_found_ok = found_empty.unsqueeze(1) & (
            slot_suit.unsqueeze(1) == suit.unsqueeze(2)
        )
        nonempty_found_ok = (~found_empty).unsqueeze(1) & (
            found_rank.unsqueeze(1) == (rank.unsqueeze(2) - 1)
        ) & (found_suit.unsqueeze(1) == suit.unsqueeze(2))
        found_allowed = T.where(
            (rank == 1).unsqueeze(2), empty_found_ok, nonempty_found_ok
        )
        found_valid = active.unsqueeze(2) & found_allowed
        opp_has = nonempty[rows, opp_waste_p]
        opp_rank = top_rank[rows, opp_waste_p]
        opp_suit = top_suit[rows, opp_waste_p]
        opp_allowed = (
            active
            & opp_has.unsqueeze(1)
            & (opp_suit.unsqueeze(1) == suit)
            & (
                (opp_rank.unsqueeze(1) == (rank + 1))
                | (opp_rank.unsqueeze(1) == (rank - 1))
            )
        )
        counts = T.zeros((b, ACTION_COUNT), dtype=T.int32, device=d)
        tab_idx = self._candidate_tab_idx.reshape(1, -1).expand(b, -1)
        found_idx = self._candidate_found_idx.reshape(1, -1).expand(b, -1)
        opp_idx = self._candidate_opp_idx.reshape(1, -1).expand(b, -1)
        counts.scatter_add_(
            1, tab_idx, tab_valid.reshape(b, -1).to(T.int32)
        )
        counts.scatter_add_(
            1, found_idx, found_valid.reshape(b, -1).to(T.int32)
        )
        counts.scatter_add_(1, opp_idx, opp_allowed.to(T.int32))
        legal = counts > 0
        legal[:, IDX_PLAYER_0_1] = stock_face | (
            ~stock_nonempty & ~waste_nonempty
        )
        legal[:, IDX_PLAYER_0_0] = (
            (stock_nonempty & ~stock_face)
            | (~stock_nonempty & waste_nonempty)
        )
        legal[:, IDX_PLAYER_2_2] = reserve_nonempty & ~reserve_face
        any_foundation = found_valid.any(dim=(1, 2))
        from_tableau = found_valid[:, 3:, :].any(dim=(1, 2))
        return legal, any_foundation, from_tableau

    def _encode_state(self, piles, lengths, face_up, turn) -> T.Tensor:
        b = piles.shape[0]
        d = self.device
        s_count = TOTAL_SLOTS
        length_long = lengths.long()
        slot_pile = self._slot_pile.unsqueeze(0).expand(b, s_count)
        slot_pos = self._slot_pos.unsqueeze(0).expand(b, s_count)
        pile_len_for_slot = length_long.gather(1, slot_pile)
        valid = slot_pos < pile_len_for_slot
        card_ids = piles[:, :s_count].long()
        card_types = T.where(
            card_ids >= 0, card_ids % CARD_TYPES, T.zeros_like(card_ids)
        )
        face_slot = face_up.gather(1, card_ids.clamp(0, NUM_CARDS - 1))
        top_idx = self._pile_offsets.unsqueeze(0) + (
            length_long - 1
        ).clamp_min(0)
        top_ids = piles.gather(1, top_idx).long()
        top_face = face_up.gather(
            1, top_ids.clamp(0, NUM_CARDS - 1)
        ) & (length_long > 0)
        slot_top_face = top_face.gather(1, slot_pile)
        top_rel = pile_len_for_slot - 1
        player_visible = (
            valid
            & (slot_pile < 6)
            & (slot_pos == top_rel)
            & slot_top_face
        )
        down = valid & ~face_slot
        first_down = T.full(
            (b, NUM_PILES), 14, dtype=T.long, device=d
        ).scatter_reduce(
            1,
            slot_pile,
            T.where(down, slot_pos, T.full_like(slot_pos, 14)),
            reduce="amin",
        )
        first_down_slot = first_down.gather(1, slot_pile)
        board_visible = (
            valid
            & (slot_pile >= 6)
            & face_slot
            & (slot_top_face | (slot_pos < first_down_slot))
        )
        visible = (player_visible | board_visible) & (card_ids >= 0)
        rows = T.arange(b, device=d).view(b, 1)
        flat_obs = (
            rows * OBS_DIM
            + self._slot_obs_base.unsqueeze(0)
            + card_types
        )
        scratch = T.full((), b * OBS_DIM, dtype=T.long, device=d)
        target = T.where(visible, flat_obs, scratch).reshape(-1)
        obs_flat = T.zeros(b * OBS_DIM + 1, dtype=T.int32, device=d)
        obs_flat.scatter_add_(0, target, visible.reshape(-1).to(T.int32))
        length_rows = length_long[:, :6]
        bucket = T.zeros((b, 6), dtype=T.long, device=d)
        bucket = T.where((length_rows > 1) & (length_rows <= 6), 1, bucket)
        bucket = T.where((length_rows > 6) & (length_rows <= 16), 2, bucket)
        bucket = T.where((length_rows > 16) & (length_rows <= 32), 3, bucket)
        bucket = T.where(length_rows > 32, 4, bucket)
        bucket_index = (
            T.arange(b, device=d).unsqueeze(1) * OBS_DIM
            + 1146
            + T.arange(6, device=d).unsqueeze(0) * 5
            + bucket
        )
        active_bucket = (length_rows > 0).to(T.int32)
        obs_flat.scatter_add_(
            0, bucket_index.reshape(-1), active_bucket.reshape(-1)
        )
        player_bit = T.where(turn == 0, 1144, 1145)
        obs_flat.scatter_add_(
            0,
            T.arange(b, device=d) * OBS_DIM + player_bit,
            T.ones(b, dtype=T.int32, device=d),
        )
        return obs_flat[:-1].clamp_max(1).to(T.int8).view(b, OBS_DIM)

    def encode(self) -> T.Tensor:
        return self._encode_state(
            self.piles, self.lengths, self.face_up, self.turn
        )

    def current_info(self) -> dict:
        legal_normal, _, _ = self._compute_legal_normal()
        running = self.is_running.unsqueeze(1)
        krips_legal = T.zeros(
            (self.batch_size, ACTION_COUNT), dtype=T.bool, device=self.device
        )
        krips_legal[:, IDX_KRIPS_CALL] = True
        krips_legal[:, IDX_KRIPS_SKIP] = True
        legal = (
            T.where(
                self.phase_off_turn.unsqueeze(1),
                krips_legal,
                legal_normal,
            )
            & running
        )
        return {
            "legal_mask": legal,
            "player_number": self.turn + 1,
            "off_turn": self.phase_off_turn.clone(),
        }

    def visible_card_mask(self) -> T.Tensor:
        b = self.piles.shape[0]
        d = self.device
        s_count = TOTAL_SLOTS
        length_long = self.lengths.long()
        slot_pile = self._slot_pile.unsqueeze(0).expand(b, s_count)
        slot_pos = self._slot_pos.unsqueeze(0).expand(b, s_count)
        pile_len_for_slot = length_long.gather(1, slot_pile)
        valid = slot_pos < pile_len_for_slot
        card_ids = self.piles[:, :s_count].long()
        face_slot = self.face_up.gather(1, card_ids.clamp(0, NUM_CARDS - 1))
        top_idx = self._pile_offsets.unsqueeze(0) + (
            length_long - 1
        ).clamp_min(0)
        top_ids = self.piles.gather(1, top_idx).long()
        top_face = self.face_up.gather(
            1, top_ids.clamp(0, NUM_CARDS - 1)
        ) & (length_long > 0)
        slot_top_face = top_face.gather(1, slot_pile)
        down = valid & ~face_slot
        first_down = T.full(
            (b, NUM_PILES), 14, dtype=T.long, device=d
        ).scatter_reduce(
            1,
            slot_pile,
            T.where(down, slot_pos, T.full_like(slot_pos, 14)),
            reduce="amin",
        )
        first_down_slot = first_down.gather(1, slot_pile)
        player_visible = (
            valid
            & (slot_pile < 6)
            & (slot_pos == pile_len_for_slot - 1)
            & slot_top_face
        )
        board_visible = (
            valid
            & (slot_pile >= 6)
            & face_slot
            & (slot_top_face | (slot_pos < first_down_slot))
        )
        visible = (player_visible | board_visible) & (card_ids >= 0)
        mask_counts = T.zeros(
            (b, NUM_CARDS), dtype=T.int32, device=d
        )
        mask_counts.scatter_add_(
            1,
            card_ids.clamp(0, NUM_CARDS - 1),
            visible.to(T.int32),
        )
        return mask_counts > 0

    def card_belief_tensors(
        self,
        known_mask: T.Tensor,
        stock_depth: int,
        reserve_depth: int,
    ) -> tuple[T.Tensor, T.Tensor]:
        b = self.piles.shape[0]
        d = self.device
        key = (int(stock_depth), int(reserve_depth))
        cached = self._belief_cache.get(key)
        if cached is None:
            pile_ids: list[int] = []
            offsets: list[int] = []
            for pile_index, depth in (
                (0, stock_depth),
                (2, reserve_depth),
                (3, stock_depth),
                (5, reserve_depth),
            ):
                for offset in range(depth):
                    pile_ids.append(pile_index)
                    offsets.append(offset)
            cached = (
                T.tensor(pile_ids, dtype=T.long, device=d),
                T.tensor(offsets, dtype=T.long, device=d),
                T.tensor(
                    [int(PILE_OFFSETS_NP[pile_index]) for pile_index in pile_ids],
                    dtype=T.long,
                    device=d,
                ),
            )
            self._belief_cache[key] = cached
        belief_piles, belief_offsets, belief_pile_offsets = cached
        slot_count = belief_piles.numel()
        rows = T.arange(b, device=d)
        lengths = self.lengths[:, belief_piles].long()
        positions = lengths - 1 - belief_offsets.unsqueeze(0)
        exists = positions >= 0
        flat_index = (
            rows.unsqueeze(1) * FLAT_STRIDE
            + belief_pile_offsets.unsqueeze(0)
            + positions.clamp_min(0)
        )
        card_ids = (
            self.piles.view(-1)
            .gather(0, flat_index.reshape(-1))
            .view(b, slot_count)
            .long()
        )
        safe_ids = card_ids.clamp(0, NUM_CARDS - 1)
        known = known_mask.gather(1, safe_ids)
        card_types = card_ids % CARD_TYPES
        slots = T.where(
            exists,
            T.where(known, card_types, -1),
            -2,
        ).to(T.int8)
        known_counts = (
            known_mask[:, :CARD_TYPES].long()
            + known_mask[:, CARD_TYPES:].long()
        )
        unseen = T.clamp(2 - known_counts, min=0).to(T.int8)
        return slots, unseen

    def _reward_values(
        self,
        current_obs: T.Tensor,
        previous_obs: T.Tensor,
        before_previous_obs: T.Tensor,
        history_len: T.Tensor,
    ) -> T.Tensor:
        b = current_obs.shape[0]
        if self._zero_reward:
            return T.zeros(b, dtype=T.float32, device=self.device)
        changed = current_obs != previous_obs
        reward = T.zeros(b, dtype=T.float32, device=self.device)
        if self._no_change:
            reward = reward - self._no_change * (~changed.any(dim=1)).float()
        if self._back_forth:
            same = (before_previous_obs == current_obs).all(dim=1) & (
                history_len >= 2
            )
            reward = reward - self._back_forth * same.float()
        if self._middle:
            reward = reward + self._middle * changed[:, 728:1144].any(
                dim=1
            ).float()
        if self._player_board:
            p1_change = (
                changed[:, 0:156].any(dim=1)
                & changed[:, 312:728].any(dim=1)
            )
            p2_change = (
                changed[:, 156:312].any(dim=1)
                & changed[:, 312:728].any(dim=1)
            )
            board_change = T.where(
                self.turn == 0, p1_change, p2_change
            )
            reward = reward + self._player_board * board_change.float()
        if self._end_move or (not self._zero_reward):
            if self._end_move != 0.0 or True:
                cur_nz = current_obs != 0
                prev_nz = previous_obs != 0
                p1_put = cur_nz[:, 0:52].sum(dim=1) == (
                    prev_nz[:, 0:52].sum(dim=1) - 1
                )
                p1_stock = cur_nz[:, 52:104].sum(dim=1) + 1 == prev_nz[
                    :, 52:104
                ].sum(dim=1)
                p2_put = cur_nz[:, 156:208].sum(dim=1) == (
                    prev_nz[:, 156:208].sum(dim=1) - 1
                )
                p2_stock = cur_nz[:, 208:260].sum(dim=1) + 1 == prev_nz[
                    :, 208:260
                ].sum(dim=1)
                did_end = T.where(
                    self.turn == 0, p1_put & p1_stock, p2_put & p2_stock
                )
                end_changed = T.where(
                    self.turn == 0,
                    changed[:, 0:104].any(dim=1),
                    changed[:, 156:260].any(dim=1),
                )
                if self._end_move != 0.0:
                    reward = T.where(
                        did_end & end_changed,
                        T.full_like(reward, self._end_move),
                        reward,
                    )
        if self._new_space:
            cur_side = (current_obs[:, 312:728] != 0).reshape(b, 8, 52)
            prev_side = (previous_obs[:, 312:728] != 0).reshape(b, 8, 52)
            cur_empty = (~cur_side.any(dim=2)).sum(dim=1)
            prev_empty = (~prev_side.any(dim=2)).sum(dim=1)
            reward = reward + self._new_space * (
                cur_empty - prev_empty
            ).clamp_min(0).float()
        return T.where(history_len >= 2, reward, T.zeros_like(reward))

    def enable_compile(self, dynamic: bool = False) -> None:
        include = os.path.expanduser("~/.local/include")
        library = os.path.expanduser("~/.local/lib")
        if os.path.isdir(include) and "CPATH" not in os.environ:
            os.environ["CPATH"] = include
        if os.path.isdir(library):
            if "LIBRARY_PATH" not in os.environ:
                os.environ["LIBRARY_PATH"] = library
            if "LD_LIBRARY_PATH" not in os.environ:
                os.environ["LD_LIBRARY_PATH"] = library
        self._compiled_step = T.compile(
            self._step_eager, dynamic=dynamic
        )

    def step(
        self,
        actions,
        off_turn=None,
        auto_reset: bool = False,
        seeds=None,
        active_mask=None,
    ) -> dict:
        if self._compiled_step is not None and not auto_reset:
            if active_mask is None:
                active_mask = self._all_active
            return self._compiled_step(
                actions, off_turn=off_turn, active_mask=active_mask
            )
        return self._step_eager(
            actions,
            off_turn=off_turn,
            auto_reset=auto_reset,
            seeds=seeds,
            active_mask=active_mask,
        )

    def _step_eager(
        self,
        actions,
        off_turn=None,
        auto_reset: bool = False,
        seeds=None,
        active_mask=None,
    ) -> dict:
        b = self.batch_size
        d = self.device
        rows = T.arange(b, device=d)
        action_tensor = T.as_tensor(actions, dtype=T.long, device=d)
        if action_tensor.ndim == 0:
            action_tensor = action_tensor.expand(b).clone()
        if active_mask is None:
            active = T.ones(b, dtype=T.bool, device=d)
        else:
            active = T.as_tensor(active_mask, dtype=T.bool, device=d)
            if active.ndim == 0:
                active = active.expand(b)
        if off_turn is None:
            off_turn_mask = self.phase_off_turn.clone()
        else:
            off_mask = T.as_tensor(off_turn, dtype=T.bool, device=d)
            if off_mask.ndim == 0:
                off_mask = off_mask.expand(b)
            off_turn_mask = off_mask.clone()
        legal_normal, found_before, found_tableau_before = (
            self._compute_legal_normal()
        )
        safe_action = action_tensor.clamp(0, ACTION_COUNT - 1)
        selected_legal = legal_normal.gather(
            1, safe_action.unsqueeze(1)
        ).squeeze(1)
        normal_applied = active & (~off_turn_mask) & selected_legal
        off_call_action = action_tensor == IDX_KRIPS_CALL
        off_skip_action = action_tensor == IDX_KRIPS_SKIP
        off_applied = (
            active
            & off_turn_mask
            & (off_call_action | off_skip_action)
        )
        call_rows = active & off_turn_mask & off_call_action
        applied_any = normal_applied | off_applied
        self.move_count = self.move_count + applied_any.long()
        selected_is_foundation = self._action_dest_kind[safe_action] == 2
        selected_origin_player = self._action_origin_kind[safe_action] == 0
        selected_pass = safe_action == IDX_PLAYER_0_1
        is_krips_before = self.is_krips
        is_krips_new = (
            normal_applied
            & ~selected_pass
            & self.would_be_krips
            & found_before
            & (
                ~selected_is_foundation
                | (selected_origin_player & found_tableau_before)
            )
        )
        self.is_krips = T.where(
            normal_applied, is_krips_new, is_krips_before
        )
        (
            lengths,
            nonempty,
            top_ids,
            top_types,
            top_face,
            top_rank,
            top_suit,
            top_color,
        ) = self._pile_info()
        turn = self.turn
        cur_base = turn * 3
        stock_p = cur_base
        waste_p = cur_base + 1
        reserve_p = cur_base + 2
        stock_len_pre = lengths[rows, stock_p].long()
        stock_nonempty_pre = stock_len_pre > 0
        stock_face_pre = top_face[rows, stock_p]
        flip_stock_rows = normal_applied & (safe_action == IDX_PLAYER_0_0)
        reset_rows = flip_stock_rows & ~stock_nonempty_pre
        actual_flip_stock = flip_stock_rows & stock_nonempty_pre
        flip_reserve_rows = normal_applied & (
            safe_action == IDX_PLAYER_2_2
        )
        card_stock = top_ids[rows, stock_p].clamp(0, NUM_CARDS - 1)
        card_reserve = top_ids[rows, reserve_p].clamp(0, NUM_CARDS - 1)
        face_flip = T.zeros((b, NUM_CARDS), dtype=T.bool, device=d)
        face_flip.scatter_(
            1,
            T.stack([card_stock, card_reserve], dim=1),
            T.stack([actual_flip_stock, flip_reserve_rows], dim=1),
        )
        self.face_up = self.face_up | face_flip
        pos_cap = self._slot_positions[:MAX_CAP]
        row_base = rows * FLAT_STRIDE
        waste_base = self._pile_offsets[waste_p]
        stock_base = self._pile_offsets[stock_p]
        waste_idx = row_base.unsqueeze(1) + waste_base.unsqueeze(1) + pos_cap.unsqueeze(0)
        stock_idx = row_base.unsqueeze(1) + stock_base.unsqueeze(1) + pos_cap.unsqueeze(0)
        piles_flat_view = self.piles.view(-1)
        waste_cards = piles_flat_view[waste_idx].long()
        waste_len_pre = lengths[rows, waste_p].long()
        stock_len_now = lengths[rows, stock_p].long()
        reverse_index = (
            waste_len_pre.unsqueeze(1) - 1 - pos_cap.unsqueeze(0)
        ).clamp(0, MAX_CAP - 1)
        gathered = waste_cards.gather(1, reverse_index)
        valid_pos = pos_cap.unsqueeze(0) < waste_len_pre.unsqueeze(1)
        new_stock = T.where(
            valid_pos, gathered, T.full_like(gathered, -1)
        )
        stock_cards = piles_flat_view[stock_idx].long()
        updated_stock = T.where(
            reset_rows.unsqueeze(1), new_stock, stock_cards
        )
        piles_flat_view[stock_idx] = updated_stock.to(T.int16)
        updated_waste = T.where(
            reset_rows.unsqueeze(1),
            T.full_like(waste_cards, -1),
            waste_cards,
        )
        piles_flat_view[waste_idx] = updated_waste.to(T.int16)
        lengths[rows, stock_p] = T.where(
            reset_rows, waste_len_pre, stock_len_now
        ).to(T.int16)
        lengths[rows, waste_p] = T.where(
            reset_rows,
            T.zeros_like(waste_len_pre),
            waste_len_pre,
        ).to(T.int16)
        clear_mask = T.zeros((b, NUM_CARDS), dtype=T.int32, device=d)
        clear_values = (
            reset_rows.unsqueeze(1) & valid_pos
        ).to(T.int32)
        clear_mask.scatter_add_(
            1, gathered.clamp(0, NUM_CARDS - 1), clear_values
        )
        self.face_up = self.face_up & (clear_mask == 0)
        transfer_mask = (
            normal_applied & ~flip_stock_rows & ~flip_reserve_rows
        )
        pass_rows = transfer_mask & selected_pass
        pass_transfer = pass_rows & stock_face_pre
        other_transfer = transfer_mask & ~selected_pass
        origin_kind = self._action_origin_kind[safe_action]
        origin_idx = self._action_origin_idx[safe_action]
        dest_kind = self._action_dest_kind[safe_action]
        dest_idx = self._action_dest_idx[safe_action]
        opp_base = (1 - turn) * 3
        src_pile = T.where(
            origin_kind == 0, cur_base + origin_idx, 6 + origin_idx
        )
        dst_pile = T.where(
            dest_kind == 0,
            cur_base + dest_idx,
            T.where(
                dest_kind == 1,
                6 + dest_idx,
                T.where(dest_kind == 2, 14 + dest_idx, opp_base + 1),
            ),
        )
        call_switched = call_rows & is_krips_before
        offcall_transfer = (
            call_switched & stock_nonempty_pre & stock_face_pre
        )
        active_transfer = (
            pass_transfer | other_transfer | offcall_transfer
        )
        use_stock_waste = offcall_transfer | pass_transfer
        src_final = T.where(use_stock_waste, stock_p, src_pile)
        dst_final = T.where(use_stock_waste, waste_p, dst_pile)
        safe_src = T.where(active_transfer, src_final, 0)
        safe_dst = T.where(active_transfer, dst_final, 0)
        old_src_len = lengths[rows, safe_src].long()
        old_dst_len = lengths[rows, safe_dst].long()
        card_ids = top_ids[rows, src_final].long()
        src_slot = (old_src_len - 1).clamp_min(0)
        dst_slot = old_dst_len
        base_row = rows * FLAT_STRIDE
        scratch_index = base_row + TOTAL_SLOTS
        dst_flat = T.where(
            active_transfer,
            base_row + self._pile_offsets[safe_dst] + dst_slot,
            scratch_index,
        )
        src_flat = T.where(
            active_transfer,
            base_row + self._pile_offsets[safe_src] + src_slot,
            scratch_index,
        )
        piles_flat = self.piles.view(-1)
        piles_flat[dst_flat] = card_ids.clamp(-1, NUM_CARDS - 1).to(T.int16)
        piles_flat[src_flat] = -1
        lengths[rows, safe_src] = (
            old_src_len - active_transfer.long()
        ).to(T.int16)
        lengths[rows, safe_dst] = (
            old_dst_len + active_transfer.long()
        ).to(T.int16)
        set_face = other_transfer & (dest_kind == 1)
        face_tableau = T.zeros((b, NUM_CARDS), dtype=T.bool, device=d)
        face_tableau.scatter_(
            1,
            card_ids.clamp(0, NUM_CARDS - 1).unsqueeze(1),
            set_face.unsqueeze(1),
        )
        self.face_up = self.face_up | face_tableau
        switched = pass_rows | call_switched
        self.turn = T.where(switched, 1 - self.turn, self.turn)
        self.is_krips = T.where(call_rows, False, self.is_krips)
        res1 = lengths[:, 2].long()
        res2 = lengths[:, 5].long()
        total_zero = (res1 == 0) & (res2 == 0)
        old_last = self.last_reserve
        same = (old_last[:, 0] == res1) & (old_last[:, 1] == res2)
        zero_like = T.zeros_like(res1)
        new_counter = T.where(
            total_zero,
            zero_like,
            T.where(same, self.stalemate_counter + 1, zero_like),
        )
        self.stalemate_counter = T.where(
            normal_applied, new_counter, self.stalemate_counter
        )
        update_last = normal_applied & ~total_zero
        new_last = T.stack([res1, res2], dim=1)
        self.last_reserve = T.where(
            update_last.unsqueeze(1), new_last, self.last_reserve
        )
        turn_after = self.turn
        cur_res = T.where(turn_after == 0, res1, res2)
        opp_res = T.where(turn_after == 0, res2, res1)
        counter_now = self.stalemate_counter
        stalemate_cond = (
            normal_applied
            & (counter_now >= 150)
            & ((cur_res > 0) | (opp_res > 0))
        )
        cur_wins = stalemate_cond & (cur_res == 0) & (opp_res > 0)
        opp_wins = stalemate_cond & (cur_res > 0) & (opp_res == 0)
        won1_set = (cur_wins & (turn_after == 0)) | (
            opp_wins & (turn_after == 1)
        )
        won2_set = (cur_wins & (turn_after == 1)) | (
            opp_wins & (turn_after == 0)
        )
        self.won1 = self.won1 | won1_set
        self.won2 = self.won2 | won2_set
        no_cards1 = (
            (lengths[:, 0] == 0)
            & (lengths[:, 1] == 0)
            & (lengths[:, 2] == 0)
        )
        no_cards2 = (
            (lengths[:, 3] == 0)
            & (lengths[:, 4] == 0)
            & (lengths[:, 5] == 0)
        )
        stalemate_end = counter_now >= 150
        ended = normal_applied & (
            no_cards1 | no_cards2 | stalemate_end
        )
        self.is_running = self.is_running & ~ended
        nc1 = ended & no_cards1
        self.won1 = self.won1 | nc1
        nc2 = ended & ~no_cards1 & no_cards2
        self.won2 = self.won2 | nc2
        stalemate_only = (
            ended & ~no_cards1 & ~no_cards2 & stalemate_end
        )
        self.won1 = self.won1 | (
            stalemate_only & (res1 == 0) & (res2 > 0)
        )
        self.won2 = self.won2 | (
            stalemate_only & (res1 > 0) & (res2 == 0)
        )
        next_legal_normal, found_after, _ = self._compute_legal_normal()
        update_would = normal_applied | call_rows
        self.would_be_krips = T.where(
            update_would, found_after, self.would_be_krips
        )
        observations = self._encode_state(
            self.piles, self.lengths, self.face_up, self.turn
        )
        rewards = self._reward_values(
            observations,
            self.last_obs,
            self.before_last_obs,
            self.history_len,
        )
        rewards = T.where(active, rewards, T.zeros_like(rewards))
        self.before_last_obs = self.last_obs
        self.last_obs = observations
        self.history_len = self.history_len + active.long()
        terminated = ~self.is_running
        if self.max_episode_steps is not None:
            truncated = self.move_count >= int(self.max_episode_steps)
        else:
            truncated = T.zeros(b, dtype=T.bool, device=d)
        krips_legal = T.zeros((b, ACTION_COUNT), dtype=T.bool, device=d)
        krips_legal[:, IDX_KRIPS_CALL] = True
        krips_legal[:, IDX_KRIPS_SKIP] = True
        running = self.is_running.unsqueeze(1)
        next_legal = T.where(
            off_turn_mask.unsqueeze(1),
            next_legal_normal & running,
            krips_legal & running,
        )
        player_number = self.turn + 1
        self.phase_off_turn = T.where(
            active, ~off_turn_mask, self.phase_off_turn
        )
        info = {
            "legal_mask": next_legal,
            "player_number": player_number,
            "off_turn": self.phase_off_turn,
        }
        if auto_reset and bool(((terminated | truncated) & active).any()):
            done_rows = (terminated | truncated) & active
            sel_done = T.nonzero(done_rows, as_tuple=False).squeeze(-1)
            if seeds is not None:
                seed_list = (
                    [int(seeds)] * sel_done.numel()
                    if isinstance(seeds, (int, np.integer))
                    else list(seeds)
                )
                deck1, deck2 = self._seeded_decks(seed_list)
            else:
                deck1, deck2 = self._random_decks(sel_done.numel())
            piles, lengths_new, face_up, turn_new = self._state_from_decks(
                deck1, deck2
            )
            self._install_state(
                sel_done, piles, lengths_new, face_up, turn_new
            )
            self._finish_reset_index(sel_done)
            reset_legal, reset_found, _ = self._compute_legal_normal()
            self.would_be_krips[sel_done] = reset_found[sel_done]
            reset_obs = self.last_obs
            observations = observations.clone()
            observations[sel_done] = reset_obs[sel_done]
            next_legal = next_legal.clone()
            next_legal[sel_done] = reset_legal[sel_done] & self.is_running[
                sel_done
            ].unsqueeze(1)
            player_number = player_number.clone()
            player_number[sel_done] = self.turn[sel_done] + 1
        return {
            "observations": observations,
            "rewards": rewards,
            "terminated": terminated,
            "truncated": truncated,
            "legal_mask": next_legal,
            "player_number": player_number,
            "won1": self.won1,
            "won2": self.won2,
            "off_turn": self.phase_off_turn,
        }

    def sample_legal_actions(self, legal_mask: T.Tensor) -> T.Tensor:
        random_values = T.rand(
            legal_mask.shape, device=self.device, generator=self._generator
        )
        masked = T.where(
            legal_mask,
            random_values,
            T.full_like(random_values, -1.0),
        )
        actions = masked.argmax(dim=1)
        return actions

    def debug_state(self, index: int) -> dict:
        piles_out = []
        for pile_index in range(NUM_PILES):
            length = int(self.lengths[index, pile_index])
            offset = int(PILE_OFFSETS_NP[pile_index])
            cards = []
            for slot in range(length):
                card_id = int(self.piles[index, offset + slot])
                card_type = card_id % CARD_TYPES
                face = bool(self.face_up[index, card_id])
                cards.append((card_type, face))
            piles_out.append(cards)
        return {
            "piles": piles_out,
            "turn": int(self.turn[index]) + 1,
            "would_be_krips": bool(self.would_be_krips[index]),
            "is_krips": bool(self.is_krips[index]),
            "stalemate_counter": int(self.stalemate_counter[index]),
            "last_reserve": [
                int(self.last_reserve[index, 0]),
                int(self.last_reserve[index, 1]),
            ],
            "won1": bool(self.won1[index]),
            "won2": bool(self.won2[index]),
            "is_running": bool(self.is_running[index]),
            "move_count": int(self.move_count[index]),
        }
