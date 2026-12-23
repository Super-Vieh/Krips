from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import time

class TensorMetricBoard:
    def __init__(self, log_dir: str = "TensorMetricBoard Logs"):
        timestamp: str = time.strftime("%Y-%m-%d_%H-%M-%S")
        file_dir: str = os.path.join(log_dir, timestamp)
        self.file_dir: str = file_dir
        self.writer: SummaryWriter = SummaryWriter(log_dir = file_dir)
    def log_turn(self, current_move: int, made_moves: int, valid_moves: int, epsilon: float, total_reward: float, total_loss: float, reward_loss_ratio: float, valid_moves_ratio: float) -> None:
        self.writer.add_scalar('turn/made_moves', made_moves, current_move)
        self.writer.add_scalar('turn/valid_moves', valid_moves, current_move)
        self.writer.add_scalar('turn/epsilon', epsilon, current_move)
        self.writer.add_scalar('turn/total_reward', total_reward, current_move)
        self.writer.add_scalar('turn/total_loss', total_loss, current_move)
        self.writer.add_scalar('turn/reward_loss_ratio', reward_loss_ratio, current_move)
        self.writer.add_scalar('turn/valid_moves_ratio', valid_moves_ratio, current_move)

    def log_train(
        self,
        step: int,
        loss: float,
        mean_loss: float | None = None,
        max_loss: float | None = None,
        new_fraction: float | None = None,
    ) -> None:
        self.writer.add_scalar('train/loss', loss, step)
        if mean_loss is not None:
            self.writer.add_scalar('train/loss_window_mean', mean_loss, step)
        if max_loss is not None:
            self.writer.add_scalar('train/loss_window_max', max_loss, step)
        if new_fraction is not None:
            self.writer.add_scalar('train/new_fraction', new_fraction, step)

    def log_train_aux(self, step: int, metrics: dict) -> None:
        for key, value in metrics.items():
            name = key if key.startswith("card_") else f"card_{key}"
            self.writer.add_scalar(f'train/aux/{name}', float(value), step)

    def log_train_components(self, step: int, metrics: dict) -> None:
        for key, value in metrics.items():
            self.writer.add_scalar(f'train/components/{key}', float(value), step)

    def log_episode_age_loss(
        self,
        step: int,
        new_loss: float | None,
        old_loss: float | None,
    ) -> None:
        if new_loss is not None:
            self.writer.add_scalar('train/loss_new_episodes', new_loss, step)
        if old_loss is not None:
            self.writer.add_scalar('train/loss_old_episodes', old_loss, step)

    def log_round(self, round_index: int, epsilon: float, mean_loss: float, buffer_episodes: int, collection_seconds: float, training_seconds: float) -> None:
        self.writer.add_scalar('train/epsilon', epsilon, round_index)
        self.writer.add_scalar('train/mean_loss', mean_loss, round_index)
        self.writer.add_scalar('data/buffer_episodes', buffer_episodes, round_index)
        self.writer.add_scalar('perf/collection_seconds', collection_seconds, round_index)
        self.writer.add_scalar('perf/training_seconds', training_seconds, round_index)

    def log_games(self, round_index: int, mean_length: float, mean_reward: float, win_rate: float, loss_rate: float, draw_rate: float) -> None:
        self.writer.add_scalar('game/mean_length', mean_length, round_index)
        self.writer.add_scalar('game/mean_reward', mean_reward, round_index)
        self.writer.add_scalar('game/win_rate', win_rate, round_index)
        self.writer.add_scalar('game/loss_rate', loss_rate, round_index)
        self.writer.add_scalar('game/draw_rate', draw_rate, round_index)

    def log_evaluation(self, round_index: int, mean_length: float, mean_reward: float, win_rate: float, loss_rate: float, draw_rate: float) -> None:
        self.writer.add_scalar('eval/mean_length', mean_length, round_index)
        self.writer.add_scalar('eval/mean_reward', mean_reward, round_index)
        self.writer.add_scalar('eval/win_rate', win_rate, round_index)
        self.writer.add_scalar('eval/loss_rate', loss_rate, round_index)
        self.writer.add_scalar('eval/draw_rate', draw_rate, round_index)

    def log_monitor(self, step: int, metrics: dict) -> None:
        for key, value in metrics.items():
            tag = key if key.startswith("monitor/") else f"monitor/{key}"
            tag = tag.replace(" ", "_").replace(":", "_")
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number == number:
                self.writer.add_scalar(tag, number, step)





    def log_monitor_histogram(self, step: int, name: str, values) -> None:
        tag = name if name.startswith("monitor/") else f"monitor/{name}"
        tag = tag.replace(" ", "_").replace(":", "_")
        array = np.asarray(values, dtype=np.float32).reshape(-1)
        if array.size:
            self.writer.add_histogram(tag, array, step)

    def close(self) -> None:
        self.writer.close()


if __name__ == "__main__":
    import sys
    import webbrowser

    from tensorboard import program

    from Neuralnetwork_Stuff import CONFIG

    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir: str = os.path.join(project_root, CONFIG["tensorboard_log_dir"])

    tensorboard = program.TensorBoard()
    tensorboard.configure(argv=[sys.argv[0], "--logdir", log_dir, "--port", str(CONFIG["tensorboard_port"])])
    url: str = tensorboard.launch()
    print(f"TensorBoard läuft unter {url} (Beenden mit Strg+C)")
    webbrowser.open(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
