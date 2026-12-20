import numpy as np

from Klassen import Game
#print_bot, print_sidesplus, print_top
from .game_engine_encoder import GameEngineEncoder
from .recorder import Recorder
class RewardEngine():

    @staticmethod
    def reward(game:Game,recorder:Recorder, config: dict) -> float:
        weights: dict = config
        reward: float = 0
        #[0] and [1] if current state are list with the cards of player1 and player2
        #[2] and [3] are the lists of the playing field 3 is the list with the sidelists and 4 is the list with the centerlists
        #every ellement in the tuple is a list of lists
        if len(recorder.all_states)<=2:
            return reward
        current_state: np.ndarray =recorder.all_states[-1]
        previous_state: np.ndarray | None = recorder.all_states[-2]
        before_previous_state: np.ndarray | None = recorder.all_states[-3]
        no_change_weight = weights["no_change_penalty"]
        back_and_forth_weight = weights["back_and_forth_penalty"]
        middle_weight = weights["card_to_middle_reward"]
        player_board_weight = weights["card_player_to_board_reward"]
        end_move_weight = weights["end_move_reward"]
        space_weight = weights["new_space_reward"]
        if no_change_weight or back_and_forth_weight or middle_weight or player_board_weight or end_move_weight or space_weight:
            changed = current_state != previous_state
            if no_change_weight and not changed.any():
                reward -= no_change_weight
            if back_and_forth_weight and before_previous_state is not None:
                if np.array_equal(before_previous_state, current_state):
                    reward -= back_and_forth_weight
            if middle_weight and changed[728:1144].any():
                reward += middle_weight
            if player_board_weight and game.current_player is not None:
                player_number = game.current_player.player_number
                if player_number == 1:
                    if changed[0:156].any() and changed[312:728].any():
                        reward += player_board_weight
                elif player_number == 2:
                    if changed[156:312].any() and changed[312:728].any():
                        reward += player_board_weight
            if end_move_weight != 0 or reward != 0:
                end_changed = False
                if game.current_player is not None:
                    end_player_number = game.current_player.player_number
                    if end_player_number == 1:
                        end_changed = changed[0:104].any()
                    elif end_player_number == 2:
                        end_changed = changed[156:260].any()
                if end_changed and RewardEngine.did_end_move(game, previous_state, current_state):
                    reward = end_move_weight
            if space_weight:
                additional_spaces: int = RewardEngine.count_additional_spaces(previous_state, current_state)
                reward += additional_spaces * space_weight
            else:
                reward += 0 * space_weight
        else:
            reward += 0 * space_weight
        #print(f"the reward is {reward}")
        #if reward> 0:
        #    print_top(game)
        #    print_sidesplus(game)
        #    print_bot(game)
        return reward
    @staticmethod
    def terminal_reward(game: Game, player_number: int, config: dict) -> float:
        terminal_win: float = config["terminal_win"]
        if game.player1.won:
            return terminal_win if player_number == 1 else -terminal_win
        if game.player2.won:
            return terminal_win if player_number == 2 else -terminal_win
        return config["terminal_draw"]

    @staticmethod
    def terminal_outcome(game: Game, player_number: int) -> str:
        if game.player1.won:
            return "win" if player_number == 1 else "loss"
        if game.player2.won:
            return "win" if player_number == 2 else "loss"
        return "draw"
    #first only this function to test if the nn can atleast do leagal moves
    @staticmethod
    def did_an_action_do_something(previous_state:np.ndarray, current_state:np.ndarray)->bool:
        if np.array_equal(current_state, previous_state):
            return False

        else:
            return True

    @staticmethod
    def punish_back_and_forth(before_previous_state:np.ndarray | None, current_state:np.ndarray)->bool:
        # if the state is the same after 2 moves it means that the agent just shifted the cards
        # something similar might happen after 4 moves
        if before_previous_state is None:
            return False
        if np.array_equal(current_state, before_previous_state):
            return True
        return False
    @staticmethod
    def put_card_in_the_middel(previous_state:np.ndarray, current_state:np.ndarray)->bool:
        # the middel list are supposed to be the last 8 list in the state tensor
        if not np.array_equal(current_state[728:1144], previous_state[728:1144]):
            return True
        return False
    @staticmethod
    def card_fromplayer_toboard(game:Game, previous_state:np.ndarray, current_state:np.ndarray)->bool:
        if game.current_player is None:
            return False
        player_number = game.current_player.player_number
        if player_number == 1:
            player1_cards_changed: bool = not np.array_equal(current_state[0:156], previous_state[0:156])
            side_cards_changed: bool = not np.array_equal(current_state[312:728], previous_state[312:728])
            if player1_cards_changed and side_cards_changed:
                return True
        elif player_number == 2:
            player2_cards_changed: bool = not np.array_equal(current_state[156:312], previous_state[156:312])
            side_cards_changed: bool = not np.array_equal(current_state[312:728], previous_state[312:728])
            if player2_cards_changed and side_cards_changed:
                return True
        return False

    @staticmethod
    def did_end_move(game:Game, previous_state:np.ndarray, current_state:np.ndarray) -> bool:
        if game.current_player is None:
            return False
        player_number = game.current_player.player_number
        #wenn der Spielerhaufen um eine karte weniger hat als letzen spielzug
        if player_number == 1:
            player1_put_card: bool = (np.count_nonzero(current_state[0:52]) == np.count_nonzero(previous_state[0:52]) - 1)
            player1_stock_got_card: bool = (np.count_nonzero(current_state[52:104]) + 1 == np.count_nonzero(previous_state[52:104]))
            if player1_put_card and player1_stock_got_card:
                return True
        elif player_number == 2:
            player2_put_card: bool = (np.count_nonzero(current_state[156:208]) == np.count_nonzero(previous_state[156:208]) - 1)
            player2_stock_got_card: bool = (np.count_nonzero(current_state[208:260]) + 1 == np.count_nonzero(previous_state[208:260]))
            if player2_put_card and player2_stock_got_card:
                return True
        return False

    @staticmethod
    def count_created_spaces(state:np.ndarray)->int:
        #[312:728] are bits for the side spaces.
        # Counts all the all bits. if there are no bit meaning no cards it will be counted as one free space
        x: int = 312
        count_of_spaces: int = 0
        side_bits = state[x:x+416].tobytes()
        for i in range(0,8):
            if side_bits[i*52:(i+1)*52].count(0) == 52:
                count_of_spaces +=1
        return count_of_spaces
    @staticmethod
    def count_additional_spaces(previous_state:np.ndarray, current_state:np.ndarray)->int:
        space_last_move: int = RewardEngine.count_created_spaces(previous_state)
        space_current_move: int = RewardEngine.count_created_spaces(current_state)

        if space_last_move == space_current_move:
            return 0
        if space_current_move> space_last_move:
            return space_current_move - space_last_move
        else:
            return 0
