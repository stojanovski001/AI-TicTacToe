"""True self-play reinforcement learning - AI learns by playing against itself."""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from game import TicTacToe
from memory import ReplayMemory
from model import DQN


class SelfPlayTrainer:
    def __init__(self, device):
        self.device = device
        self.num_episodes = int(os.getenv('NUM_EPISODES', 200000))
        self.gamma = float(os.getenv('GAMMA', 0.95))
        self.epsilon_start = float(os.getenv('EPSILON_START', 1.0))
        self.epsilon_end = float(os.getenv('EPSILON_END', 0.01))
        self.epsilon_decay = float(os.getenv('EPSILON_DECAY', 100000))
        self.learning_rate = float(os.getenv('LEARNING_RATE', 0.0005))
        self.target_update = int(os.getenv('TARGET_UPDATE', 1000))
        self.memory_capacity = int(os.getenv('MEMORY_CAPACITY', 500000))
        self.batch_size = int(os.getenv('BATCH_SIZE', 2048))
        self.parallel_games = int(os.getenv('PARALLEL_GAMES', 256))
        self.model_path = 'tic_tac_toe_model_v3.pth'

        # Single policy network - plays both sides
        self.policy_net = DQN(device).to(device)

        # Load existing model if available
        if os.path.exists(self.model_path):
            print(f"Loading existing model from {self.model_path}")
            self.policy_net.load_state_dict(torch.load(self.model_path, map_location=device))

        # Target network for stable Q-learning
        self.target_net = DQN(device).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.memory = ReplayMemory(self.memory_capacity)
        self.steps_done = 0

    def get_epsilon(self):
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-1. * self.steps_done / self.epsilon_decay)

    def normalize_board(self, board, player):
        """Normalize board so current player's pieces are +1, opponent's are -1."""
        return [cell * player for cell in board]

    def select_action(self, board, player, epsilon):
        """Select action using epsilon-greedy."""
        available = [i for i in range(9) if board[i] == 0]

        if random.random() < epsilon:
            return random.choice(available)

        normalized = torch.FloatTensor(self.normalize_board(board, player)).to(self.device)

        with torch.no_grad():
            q_values = self.policy_net(normalized)
            for i in range(9):
                if i not in available:
                    q_values[i] = -float('inf')
            return torch.argmax(q_values).item()

    def optimize_model(self):
        if len(self.memory) < self.batch_size:
            return

        transitions = self.memory.sample(self.batch_size)
        batch_state, batch_action, batch_reward, batch_next_state, batch_done = zip(*transitions)

        batch_state = torch.stack(batch_state)
        batch_action = torch.tensor(batch_action, dtype=torch.long).unsqueeze(1).to(self.device)
        batch_reward = torch.tensor(batch_reward, dtype=torch.float32).to(self.device)
        batch_next_state = torch.stack(batch_next_state)
        batch_done = torch.tensor(batch_done, dtype=torch.float32).to(self.device)

        state_action_values = self.policy_net(batch_state).gather(1, batch_action)

        with torch.no_grad():
            next_state_values = self.target_net(batch_next_state).max(1)[0]
            next_state_values = next_state_values * (1 - batch_done)

        expected_state_action_values = batch_reward + (self.gamma * next_state_values)

        loss_fn = nn.SmoothL1Loss()
        loss = loss_fn(state_action_values.squeeze(), expected_state_action_values)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

    def select_actions_batch(self, boards, players, epsilon):
        """Select actions for multiple games at once using batched GPU inference."""
        batch_size = len(boards)
        actions = []

        # Prepare batch of normalized states
        states = []
        available_masks = []
        for board, player in zip(boards, players):
            norm = self.normalize_board(board, player)
            states.append(norm)
            available_masks.append([i for i in range(9) if board[i] == 0])

        states_tensor = torch.FloatTensor(states).to(self.device)

        # Get Q-values for all states at once
        with torch.no_grad():
            q_values = self.policy_net(states_tensor)

        # Select actions
        for i in range(batch_size):
            available = available_masks[i]
            if random.random() < epsilon:
                actions.append(random.choice(available))
            else:
                q = q_values[i].clone()
                for j in range(9):
                    if j not in available:
                        q[j] = -float('inf')
                actions.append(torch.argmax(q).item())

        return actions

    def play_parallel_games(self, num_games, epsilon):
        """Play multiple games in parallel, return all experiences."""
        games = [TicTacToe() for _ in range(num_games)]
        for g in games:
            g.reset()

        histories = [[] for _ in range(num_games)]
        current_players = [1] * num_games
        active = list(range(num_games))  # Indices of games still running

        while active:
            # Gather states for active games
            boards = [games[i].board for i in active]
            players = [current_players[i] for i in active]

            # Batch action selection
            actions = self.select_actions_batch(boards, players, epsilon)

            # Execute actions and update histories
            still_active = []
            for idx, game_idx in enumerate(active):
                game = games[game_idx]
                player = current_players[game_idx]
                action = actions[idx]

                # Store state before action
                norm_state = self.normalize_board(game.board, player)
                state_tensor = torch.FloatTensor(norm_state).to(self.device)

                # Execute action
                game.step(action, player)

                histories[game_idx].append({
                    'player': player,
                    'state': state_tensor,
                    'action': action,
                    'board_after': game.board.copy()
                })

                # Switch player
                current_players[game_idx] = -player

                if not game.done:
                    still_active.append(game_idx)

            active = still_active

        # Return histories and winners
        return [(histories[i], games[i].winner) for i in range(num_games)]

    def play_game(self, epsilon):
        """Play one game, return experiences for both players and game result."""
        game = TicTacToe()
        game.reset()

        # Track history: list of (player, normalized_state, action, raw_board_after)
        history = []
        current_player = 1

        while not game.done:
            # Get normalized state for current player
            norm_state = self.normalize_board(game.board, current_player)
            state_tensor = torch.FloatTensor(norm_state).to(self.device)

            # Select and execute action
            action = self.select_action(game.board, current_player, epsilon)
            game.step(action, current_player)

            # Store in history
            history.append({
                'player': current_player,
                'state': state_tensor,
                'action': action,
                'board_after': game.board.copy()
            })

            current_player = -current_player

        return history, game.winner

    def process_game(self, history, winner):
        """Convert game history to training experiences."""
        # Determine rewards
        if winner == 1:
            rewards = {1: 1.0, -1: -1.0}
        elif winner == -1:
            rewards = {1: -1.0, -1: 1.0}
        else:
            rewards = {1: 0.3, -1: 0.3}  # Draw

        # Process each move
        for i, move in enumerate(history):
            player = move['player']
            state = move['state']
            action = move['action']

            # Find next state for this player (after opponent moves)
            next_move_idx = None
            for j in range(i + 1, len(history)):
                if history[j]['player'] == player:
                    next_move_idx = j
                    break

            if next_move_idx is not None:
                # Not terminal - next state is board before player's next move
                # (which is after opponent moved)
                next_board = history[next_move_idx - 1]['board_after']
                next_state = torch.FloatTensor(self.normalize_board(next_board, player)).to(self.device)
                done = False
                reward = 0.0
            else:
                # Terminal - this was player's last move
                next_state = torch.zeros(9).to(self.device)
                done = True
                reward = rewards[player]

            self.memory.push((state, action, reward, next_state, done))

    def train(self):
        wins_x, wins_o, draws = 0, 0, 0
        best_draw_rate = 0
        episode = 0

        print(f"Training with {self.parallel_games} parallel games, batch size {self.batch_size}")

        while episode < self.num_episodes:
            epsilon = self.get_epsilon()

            # Play multiple games in parallel
            results = self.play_parallel_games(self.parallel_games, epsilon)

            for history, winner in results:
                self.steps_done += len(history)
                self.process_game(history, winner)

                if winner == 1:
                    wins_x += 1
                elif winner == -1:
                    wins_o += 1
                else:
                    draws += 1

                episode += 1

            # More optimization steps with larger batches
            for _ in range(8):
                self.optimize_model()

            # Update target network
            if episode % self.target_update == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            # Print progress
            if episode % 10000 < self.parallel_games:
                total = wins_x + wins_o + draws
                if total > 0:
                    draw_rate = 100 * draws / total
                    print(f"Episode {episode}/{self.num_episodes} | "
                          f"X: {100*wins_x/total:.1f}% | "
                          f"O: {100*wins_o/total:.1f}% | "
                          f"Draws: {draw_rate:.1f}% | "
                          f"Eps: {epsilon:.3f}")

                    # Save best model
                    if draw_rate > best_draw_rate:
                        best_draw_rate = draw_rate
                        torch.save(self.policy_net.state_dict(), self.model_path)
                        print(f"  -> New best! Saved model with {draw_rate:.1f}% draws")

                    wins_x, wins_o, draws = 0, 0, 0

        # Final save
        torch.save(self.policy_net.state_dict(), self.model_path)
        print(f"\nTraining complete! Model saved to {self.model_path}")
        print(f"Best draw rate achieved: {best_draw_rate:.1f}%")

        return self.policy_net


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print('Starting true self-play RL training...')
    print('The AI learns by playing against itself - no expert knowledge.\n')

    trainer = SelfPlayTrainer(device)
    trainer.train()


if __name__ == "__main__":
    main()
