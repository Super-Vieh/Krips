

from .card_property_enum import CardType,CardValue
# Die Kartenklasse ist eine Einzelne Karte auf der die meisten Operation durchgeführt werden.
# Wichtig es ist nicht zu verwechseln mit der Klasse MKarte die die Karte auf dem Bildschirm darstellt.

_SUIT_INDEX = {
    CardType.Pik: 0,
    CardType.Coeur: 1,
    CardType.Treff: 2,
    CardType.Karro: 3,
}


class Card:
    def __init__(self, card_type: CardType, value: CardValue) -> None:
        self.card_type: CardType  = card_type
        self.card_rank: CardValue = value
        self.is_face_up:bool = False
        self._suit: int = _SUIT_INDEX[card_type]
        self._rank: int = value.value
        self._color: int = self._suit & 1
        self._bit_index: int = self._suit * 13 + self._rank - 1

    farbe:str


    @property
    def farbe(self) -> str:
        if self._color == 0:
            return "Schwarz"
        else:
            return "Rot"
