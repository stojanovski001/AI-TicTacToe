import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
from game import TicTacToe
from memory import ReplayMemory
from model import DQN
from minimax import get_minimax_action

class Trainer:
    def __init__(self, device, policy_net=None):
        self.device = device
        self.num_episodes = int(os.getenv('NUM_EPISODES', 50000))
        self.gamma = float(os.getenv('GAMMA', 0.99))
        self.epsilon_start = float(os.getenv('EPSILON_START', 1.0))
        self.epsilon_end = float(os.getenv('EPSILON_END', 0.01))
        self.epsilon_decay = float(os.getenv('EPSILON_DECAY', 25000))
        self.learning_rate = float(os.getenv('LEARNING_RATE', 0.001))
        self.target_update = int(os.getenv('TARGET_UPDATE', 1000))
        self.memory_capacity = int(os.getenv('MEMORY_CAPACITY', 10000))
        self.batch_size = int(os.getenv('BATCH_SIZE', 512))
        self.model_path = os.getenv('MODEL_PATH', 'tic_tac_toe_model_v2.pth')

        if policy_net is None:
            self.policy_net = DQN(device).to(device)
        else:
            self.policy_net = policy_net.to(device)
            self.policy_net.train()  # Set model to training mode

        self.opponent_net = DQN(device).to(device)
        self.opponent_net.load_state_dict(self.policy_net.state_dict())
        self.opponent_net.eval()  # Opponent net in evaluation mode

        self.target_net = DQN(device).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.memory = ReplayMemory(self.memory_capacity)

        self.steps_done = 0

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

        # Compute Q(s_t, a)
        state_action_values = self.policy_net(batch_state).gather(1, batch_action)

        # Compute V(s_{t+1}) for all next states
        with torch.no_grad():
            next_state_values = self.target_net(batch_next_state).max(1)[0]
            next_state_values = next_state_values * (1 - batch_done)

        # Compute the expected Q values
        expected_state_action_values = batch_reward + (self.gamma * next_state_values)

        # Compute loss
        loss_fn = nn.MSELoss()
        loss = loss_fn(state_action_values.squeeze(), expected_state_action_values)

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def select_action(self, state, available_actions, epsilon, use_policy=True):
        """Select action using epsilon-greedy strategy."""
        if random.random() < epsilon:
            return random.choice(available_actions)
        else:
            net = self.policy_net if use_policy else self.opponent_net
            with torch.no_grad():
                q_values = net(state)
                masked_q_values = q_values.clone()
                for i in range(9):
                    if i not in available_actions:
                        masked_q_values[i] = -float('inf')
                return torch.argmax(masked_q_values).item()

    def train(self):
        wins, draws, losses = 0, 0, 0

        for episode in range(self.num_episodes):
            game = TicTacToe()
            state = torch.FloatTensor(game.reset()).to(self.device)
            done = False

            # Alternate training as X (player 1) and O (player -1)
            ai_player = 1 if episode % 2 == 0 else -1
            opponent_player = -ai_player
            current_player = 1  # X always goes first

            while not done:
                epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                    np.exp(-1. * self.steps_done / self.epsilon_decay)

                if current_player == ai_player:
                    # AI's turn - use policy_net with exploration
                    action = self.select_action(state, game.available_actions(), epsilon, use_policy=True)
                    next_state_np, reward, done = game.step(action, current_player)
                    next_state = torch.FloatTensor(next_state_np).to(self.device)

                    # Adjust reward from AI's perspective
                    if done:
                        if reward == 0:  # Draw
                            final_reward = 0.5
                        elif (reward == 1 and ai_player == 1) or (reward == -1 and ai_player == -1):
                            final_reward = 1.0  # AI won
                        else:
                            final_reward = -1.0  # AI lost
                    else:
                        final_reward = 0.0

                    # Store transition
                    self.memory.push((state, action, final_reward, next_state, done))
                    self.steps_done += 1
                    self.optimize_model()

                    if self.steps_done % self.target_update == 0:
                        self.target_net.load_state_dict(self.policy_net.state_dict())
                else:
                    # Opponent's turn - use perfect minimax player
                    action = get_minimax_action(game.board, current_player)
                    next_state_np, reward, done = game.step(action, current_player)
                    next_state = torch.FloatTensor(next_state_np).to(self.device)

                    # If opponent won, penalize AI's last move
                    if done and game.winner == opponent_player:
                        self.memory.push((state, action, -1.0, next_state, done))

                state = next_state
                current_player = -current_player  # Switch players

            # Track statistics
            if game.winner == ai_player:
                wins += 1
            elif game.winner == opponent_player:
                losses += 1
            else:
                draws += 1


            # Print progress every 1000 episodes
            if (episode + 1) % 1000 == 0:
                total = wins + draws + losses
                print(f"Episode {episode + 1}/{self.num_episodes} | "
                      f"Wins: {wins} ({100*wins/total:.1f}%) | "
                      f"Draws: {draws} ({100*draws/total:.1f}%) | "
                      f"Losses: {losses} ({100*losses/total:.1f}%) | "
                      f"Epsilon: {epsilon:.3f}")
                wins, draws, losses = 0, 0, 0

        # Save the trained model
        torch.save(self.policy_net.state_dict(), self.model_path)
        print(f"Training complete and model saved to {self.model_path}")

        return self.policy_net
