import numpy as np
import torch as T
import torch.nn.functional as F


CARD_TYPE_COUNT = 52


def visible_cards(game) -> list:
    cards = []
    player_piles = (
        game.player1.player_stock,
        game.player1.player_waste,
        game.player1.player_reserve,
        game.player2.player_stock,
        game.player2.player_waste,
        game.player2.player_reserve,
    )
    for pile in player_piles:
        if pile:
            last_card = pile[-1]
            if last_card.is_face_up:
                cards.append(last_card)
    for pile in game.board.tableau:
        if pile:
            if pile[-1].is_face_up:
                for card in pile:
                    if card.is_face_up:
                        cards.append(card)
            else:
                for card in pile:
                    if card.is_face_up:
                        cards.append(card)
                    else:
                        break
    for pile in game.board.foundations:
        if pile:
            if pile[-1].is_face_up:
                for card in pile:
                    if card.is_face_up:
                        cards.append(card)
            else:
                for card in pile:
                    if card.is_face_up:
                        cards.append(card)
                    else:
                        break
    return cards


def update_known_cards(known_cards: dict, game) -> None:
    for card in visible_cards(game):
        known_cards[id(card)] = card._bit_index


def total_card_slots(stock_depth: int, reserve_depth: int) -> int:
    return 2 * int(stock_depth) + 2 * int(reserve_depth)


def _all_cards(game) -> list:
    cards = []
    for player in (game.player1, game.player2):
        for pile in player.player_piles:
            cards.extend(pile)
    for pile in game.board.tableau:
        cards.extend(pile)
    for pile in game.board.foundations:
        cards.extend(pile)
    return cards


def build_card_belief(
    game,
    known_cards: dict,
    stock_depth: int,
    reserve_depth: int,
) -> tuple[np.ndarray, np.ndarray]:
    total_counts = np.zeros(CARD_TYPE_COUNT, dtype=np.int32)
    for card in _all_cards(game):
        total_counts[card._bit_index] += 1
    known_counts = np.zeros(CARD_TYPE_COUNT, dtype=np.int32)
    for bit_index in known_cards.values():
        if 0 <= bit_index < CARD_TYPE_COUNT:
            known_counts[bit_index] += 1
    unseen_counts = np.maximum(total_counts - known_counts, 0).astype(np.int8)
    ordered = (
        (game.player1.player_stock, int(stock_depth)),
        (game.player1.player_reserve, int(reserve_depth)),
        (game.player2.player_stock, int(stock_depth)),
        (game.player2.player_reserve, int(reserve_depth)),
    )
    slot_values = []
    for pile, depth in ordered:
        pile_length = len(pile)
        for offset in range(depth):
            index = pile_length - 1 - offset
            if index < 0:
                slot_values.append(-2)
            else:
                card = pile[index]
                if id(card) in known_cards:
                    slot_values.append(int(card._bit_index))
                else:
                    slot_values.append(-1)
    slots = np.asarray(slot_values, dtype=np.int8)
    return slots, unseen_counts


def select_aux_targets(slots, unseen_counts, positions=None):
    if positions is None:
        return slots, unseen_counts
    index = positions.to(device=slots.device, dtype=T.long)
    return (
        slots.index_select(1, index),
        unseen_counts.index_select(1, index),
    )


def card_distribution_loss(
    logits,
    slots,
    unseen_counts,
    known_weight: float = 1.0,
    compute_metrics: bool = True,
):
    if logits is None or slots is None or unseen_counts is None:
        return None, {}
    slots = slots.to(device=logits.device, dtype=T.long)
    unseen = unseen_counts.to(device=logits.device, dtype=T.float32)
    occupied = slots != -2
    known = occupied & (slots >= 0)
    unseen_total = unseen.sum(dim=-1, keepdim=True)
    unknown = occupied & (slots == -1) & (unseen_total > 0)
    valid = known | unknown
    known_weight = float(known_weight)
    lse = T.logsumexp(logits.float(), dim=-1)
    safe_index = slots.clamp_min(0)
    known_logits = (
        logits.gather(-1, safe_index.unsqueeze(-1)).squeeze(-1).float()
    )
    known_log_probs = known_logits - lse
    known_mask = known.float()
    unknown_mask = unknown.float()
    target = unseen / unseen_total.clamp_min(1.0)
    expected_logits = (
        T.matmul(logits, target.to(dtype=logits.dtype).unsqueeze(-1))
        .squeeze(-1)
        .float()
    )
    unknown_loss = lse - expected_logits
    known_loss_tensor = -known_log_probs * known_mask
    total_loss = (
        known_weight * known_loss_tensor.sum()
        + (unknown_loss * unknown_mask).sum()
    )
    count = valid.sum().float().clamp_min(1.0)
    if known_weight != 1.0:
        count = (
            known_weight * known.float().sum() + unknown.float().sum()
        ).clamp_min(1.0)
    loss = total_loss / count
    metrics: dict[str, float] = {}
    if compute_metrics:
        with T.no_grad():
            metrics["loss"] = float(loss)
            metrics["slots"] = float(valid.sum())
            if bool(known.any()):
                predicted = logits[known].argmax(dim=-1)
                known_slots = slots[known]
                known_count = known_mask.sum().clamp_min(1.0)
                metrics["known_accuracy"] = float(
                    (predicted == known_slots).float().sum() / known_count
                )
                metrics["known_probability"] = float(
                    known_log_probs.exp()[known].mean()
                )
                metrics["known_loss"] = float(
                    known_loss_tensor.sum() / known_count
                )
                metrics["known_slots"] = float(known_mask.sum())
            if bool(unknown.any()):
                probs = T.exp(logits.float() - lse.unsqueeze(-1))
                possible = (unseen > 0).float()
                possible_mass = (
                    probs * possible.unsqueeze(-2)
                ).sum(dim=-1)
                unknown_count = unknown_mask.sum().clamp_min(1.0)
                metrics["unknown_possible_probability"] = float(
                    possible_mass[unknown].mean()
                )
                metrics["unknown_impossible_probability"] = float(
                    (1.0 - possible_mass)[unknown].mean()
                )
                metrics["unknown_loss"] = float(
                    (unknown_loss * unknown_mask).sum() / unknown_count
                )
                metrics["unknown_slots"] = float(unknown_mask.sum())
    return loss, metrics
