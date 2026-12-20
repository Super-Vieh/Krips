import time

from Gymnasium import KripsEnv, RandomBot,LeakyRuleBasedBot
import random
from Neuralnetwork_Stuff import AgentTrainer, CONFIG
from Transitions import HistoryBuffer

def main() -> None:

    history_buffer: HistoryBuffer = HistoryBuffer(
        max_episodes=CONFIG["replay_buffer_size"]
    )
    agent_trainer = AgentTrainer(CONFIG, history_buffer)
    if CONFIG.get("semi_online", False):
        agent_trainer.train_semi_online(CONFIG)
        return
    epsilon = CONFIG["epsilon"]
    for round_index in range(CONFIG["training_rounds"]):
        seed = CONFIG["seed"] if CONFIG["seed"] is not None else random.randrange(2 ** 32)
        round_config = dict(CONFIG, seed=seed, epsilon=epsilon)
        previous_episodes = len(history_buffer.history)
        collection_start = time.perf_counter()
        history_buffer = agent_trainer.run_agent_batched(round_config)
        collection_end = time.perf_counter()
        new_episodes = history_buffer.history[previous_episodes:]
        if new_episodes:
            mean_length = sum(
                1 for episode in new_episodes
                for state in episode.state_history
                if state.player_number == 1
            ) / len(new_episodes)
            mean_reward = sum(
                sum(state.reward for state in episode.state_history if state.player_number == 1)
                for episode in new_episodes
            ) / len(new_episodes)
            outcomes = [episode.terminal_outcomes[1] for episode in new_episodes]
            wins = sum(1 for outcome in outcomes if outcome == "win")
            losses = sum(1 for outcome in outcomes if outcome == "loss")
            draws = sum(1 for outcome in outcomes if outcome == "draw")
            agent_trainer.tensorboard.log_games(
                round_index, mean_length, mean_reward,
                wins / len(new_episodes), losses / len(new_episodes),
                draws / len(new_episodes),
            )
        history_buffer.trim()
        training_start = time.perf_counter()
        mean_loss = agent_trainer.train_agent(round_config, len(new_episodes))
        training_end = time.perf_counter()
        if mean_loss is not None:
            agent_trainer.tensorboard.log_round(
                round_index, epsilon, mean_loss, len(history_buffer.history),
                collection_end - collection_start, training_end - training_start,
            )
        epsilon = max(CONFIG["epsilon_min"], epsilon * CONFIG["epsilon_decay"])
        print(f"Runde {round_index + 1}/{CONFIG['training_rounds']}: seed {seed}, epsilon {epsilon:.4f}")
    agent_trainer.tensorboard.close()
"""
    #seed = random.randint(0, 2 ** 32 - 1)
    seed = 44
    start = time.perf_counter()
    env = KripsEnv()
    observation , (info) = env.reset(seed)
    legal_moves, player_number = (info["legal_moves"], info["player_number"])
    bot1 = LeakyRuleBasedBot(seed)
    bot2 = LeakyRuleBasedBot(seed)

    while True:
            if player_number == 1:
                move = bot1.act(env.game,legal_moves)
                (_, _, terminated, truncated, info) = env.step(move,False)
                legal_moves,player_number = (info["legal_moves"],info["player_number"])
                if terminated or truncated :
                    break
                move = bot2.act_off_turn(env.game,legal_moves)
                (_, _, terminated, truncated, info) = env.step(move,True)
                legal_moves, player_number = (info["legal_moves"],info["player_number"])
            if player_number == 2:
                move = bot2.act(env.game,legal_moves)
                (_, _, terminated, truncated, info) = env.step(move,False)
                legal_moves ,player_number= (info["legal_moves"],info["player_number"])
                if terminated or truncated:
                    break
                move = bot1.act_off_turn(env.game,legal_moves)
                (_, _, terminated, truncated, info) = env.step(move,True)
                legal_moves, player_number = (info["legal_moves"],info["player_number"])


    env.render()
    dauer = time.perf_counter() - start
    print(dauer)


"""





# GUI- und Trainings-Variante. Die schweren Importe werden nur dort gebraucht:
# from Datenbank.datenbank import Database
# from Pygame import GUI, MKarte
"""

    for i in range(0,40):
        trainer = AgentTrainer()
        trainer.load_nn("Agent1.txt", "Agent2.txt")
        trainer.train_agents_and_store(1, 2000, 0.9, 0.9, 0.9999)
        #trainer.train_agents_and_replay(20, 2000, 0.9, 0.9, 0.9999)

        #play_from_db(game1,db,6)
        #gui = GUI(game1)
        #gui.instance()

        #play_console(game1,db)
        #pygame.quit()


        #db.verbindung_schliessen()

"""

if __name__ == "__main__":
    main()
