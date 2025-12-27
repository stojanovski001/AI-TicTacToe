"""GPU-accelerated self-play training with vectorized games."""
import torch
import torch.nn as nn
import torch.optim as optim
import os
from model import DQN


class GPUReplayBuffer:
    """Replay buffer stored entirely on GPU."""
    def __init__(self, capacity, state_dim, device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros(capacity, state_dim, device=device)
        self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.rewards = torch.zeros(capacity, device=device)
        self.next_states = torch.zeros(capacity, state_dim, device=device)
        self.dones = torch.zeros(capacity, device=device)

    def push_batch(self, states, actions, rewards, next_states, dones):
        """Push a batch of experiences."""
        batch_size = states.shape[0]
        if batch_size == 0:
            return

        # Handle wraparound
        end_ptr = self.ptr + batch_size
        if end_ptr <= self.capacity:
            self.states[self.ptr:end_ptr] = states
            self.actions[self.ptr:end_ptr] = actions
            self.rewards[self.ptr:end_ptr] = rewards
            self.next_states[self.ptr:end_ptr] = next_states
            self.dones[self.ptr:end_ptr] = dones
        else:
            # Split into two parts
            first_part = self.capacity - self.ptr
            self.states[self.ptr:] = states[:first_part]
            self.actions[self.ptr:] = actions[:first_part]
            self.rewards[self.ptr:] = rewards[:first_part]
            self.next_states[self.ptr:] = next_states[:first_part]
            self.dones[self.ptr:] = dones[:first_part]

            second_part = batch_size - first_part
            self.states[:second_part] = states[first_part:]
            self.actions[:second_part] = actions[first_part:]
            self.rewards[:second_part] = rewards[first_part:]
            self.next_states[:second_part] = next_states[first_part:]
            self.dones[:second_part] = dones[first_part:]

        self.ptr = (self.ptr + batch_size) % self.capacity
        self.size = min(self.size + batch_size, self.capacity)

    def sample(self, batch_size):
        """Sample a batch - already on GPU."""
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.dones[idx])

    def __len__(self):
        return self.size


class GPUTrainer:
    def __init__(self, device):
        self.device = device
        self.num_episodes = int(os.getenv('NUM_EPISODES', 2000000))
        self.gamma = float(os.getenv('GAMMA', 0.99))
        self.epsilon_start = float(os.getenv('EPSILON_START', 1.0))
        self.epsilon_end = float(os.getenv('EPSILON_END', 0.01))
        self.epsilon_decay = float(os.getenv('EPSILON_DECAY', 500000))
        self.learning_rate = float(os.getenv('LEARNING_RATE', 0.0005))
        self.target_update = int(os.getenv('TARGET_UPDATE', 500))
        self.memory_capacity = int(os.getenv('MEMORY_CAPACITY', 500000))
        self.batch_size = int(os.getenv('BATCH_SIZE', 16384))
        self.num_parallel = int(os.getenv('PARALLEL_GAMES', 8192))
        self.model_path = 'tic_tac_toe_model_v3.pth'

        # Win patterns on GPU
        self.win_patterns = torch.tensor([
            [0, 1, 2], [3, 4, 5], [6, 7, 8],
            [0, 3, 6], [1, 4, 7], [2, 5, 8],
            [0, 4, 8], [2, 4, 6]
        ], device=device)

        # Networks
        self.policy_net = DQN(device).to(device)
        if os.path.exists(self.model_path):
            print(f"Loading existing model from {self.model_path}")
            self.policy_net.load_state_dict(torch.load(self.model_path, map_location=device))

        self.target_net = DQN(device).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.learning_rate)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=50000, gamma=0.5)
        self.memory = GPUReplayBuffer(self.memory_capacity, 9, device)
        self.steps_done = 0

    def get_epsilon(self):
        import math
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            math.exp(-1. * self.steps_done / self.epsilon_decay)

    def check_winners(self, boards):
        """Check for winners in all boards. Returns winner tensor (1, -1, or 0)."""
        winners = torch.zeros(boards.shape[0], device=self.device)
        for pattern in self.win_patterns:
            line_sum = boards[:, pattern].sum(dim=1)
            winners[(line_sum == 3) & (winners == 0)] = 1
            winners[(line_sum == -3) & (winners == 0)] = -1
        return winners

    def select_actions_gpu(self, boards, players, epsilon):
        """Select actions for all games using GPU."""
        n = boards.shape[0]

        # Normalize boards to current player perspective
        norm_boards = boards * players.unsqueeze(1)

        # Get Q-values
        with torch.no_grad():
            q_values = self.policy_net(norm_boards)

        # Mask invalid moves
        invalid = (boards != 0)
        q_values[invalid] = -float('inf')

        # Epsilon-greedy
        random_mask = torch.rand(n, device=self.device) < epsilon
        random_actions = torch.zeros(n, dtype=torch.long, device=self.device)

        # For random actions, sample from available moves
        available = (boards == 0).float()
        # Add small noise to break ties and use multinomial for random selection
        random_probs = available + 1e-10
        random_actions = torch.multinomial(random_probs, 1).squeeze(1)

        # Greedy actions
        greedy_actions = q_values.argmax(dim=1)

        actions = torch.where(random_mask, random_actions, greedy_actions)
        return actions

    def play_batch(self, epsilon):
        """Play a batch of games entirely on GPU."""
        n = self.num_parallel
        boards = torch.zeros(n, 9, device=self.device)
        players = torch.ones(n, device=self.device)  # 1 = X starts
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        winners = torch.zeros(n, device=self.device)

        # Store experiences: list of (states, actions, players) per step
        history = []

        for step in range(9):  # Max 9 moves
            if done.all():
                break

            active = ~done

            # Store current state for active games
            norm_states = (boards * players.unsqueeze(1))[active]
            current_players = players[active].clone()

            # Select actions
            actions = self.select_actions_gpu(boards, players, epsilon)

            # Store experience
            history.append({
                'active_mask': active.clone(),
                'states': norm_states,
                'actions': actions[active].clone(),
                'players': current_players
            })

            # Execute actions on active games
            batch_idx = torch.arange(n, device=self.device)
            boards[batch_idx[active], actions[active]] = players[active]

            # Check winners
            new_winners = self.check_winners(boards)
            just_won = (new_winners != 0) & ~done
            winners[just_won] = new_winners[just_won]
            done[just_won] = True

            # Check draws
            board_full = (boards != 0).all(dim=1)
            done[board_full] = True

            # Switch players
            players[~done] *= -1

        return history, winners, done

    def process_batch_gpu(self, history, winners):
        """Fully vectorized Monte Carlo - store all moves with discounted final reward."""
        if not history:
            return

        # Process each step - all moves get discounted reward based on outcome
        for step_idx, step_data in enumerate(history):
            states = step_data['states']
            actions = step_data['actions']
            players = step_data['players']
            active_mask = step_data['active_mask']

            if states.shape[0] == 0:
                continue

            active_indices = torch.where(active_mask)[0]
            n = states.shape[0]

            # Get winners for these games (vectorized)
            game_winners = winners[active_indices]

            # Compute rewards: +1 win, -2 loss, +0.5 draw (vectorized)
            rewards = torch.zeros(n, device=self.device)
            rewards[game_winners == players] = 1.0
            rewards[game_winners == -players] = -2.0
            rewards[game_winners == 0] = 0.5

            # Discount based on how many moves until game end
            steps_to_end = len(history) - step_idx
            discount = self.gamma ** (steps_to_end - 1)
            rewards = rewards * discount

            # All stored as terminal (Monte Carlo style)
            next_states = torch.zeros(n, 9, device=self.device)
            dones = torch.ones(n, device=self.device)

            self.memory.push_batch(states, actions, rewards, next_states, dones)

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return

        # Sample directly returns GPU tensors
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        state_action_values = self.policy_net(states).gather(1, actions.unsqueeze(1))

        with torch.no_grad():
            next_state_values = self.target_net(next_states).max(1)[0]
            next_state_values = next_state_values * (1 - dones)

        expected = rewards + self.gamma * next_state_values

        loss = nn.SmoothL1Loss()(state_action_values.squeeze(), expected)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

    def train(self):
        print(f"GPU Training: {self.num_parallel} parallel games, batch {self.batch_size}")

        wins_x, wins_o, draws = 0, 0, 0
        best_draw_rate = 0
        episode = 0

        while episode < self.num_episodes:
            epsilon = self.get_epsilon()

            # Play batch of games
            history, winners, _ = self.play_batch(epsilon)
            self.steps_done += len(history) * self.num_parallel

            # Process experiences (GPU-accelerated)
            self.process_batch_gpu(history, winners)

            # Count outcomes
            wins_x += (winners == 1).sum().item()
            wins_o += (winners == -1).sum().item()
            draws += (winners == 0).sum().item()
            episode += self.num_parallel

            # Optimize
            for _ in range(16):
                self.optimize()

            # Update learning rate
            self.scheduler.step()

            # Update target
            if (episode // self.num_parallel) % self.target_update == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            # Print progress
            if episode % 10000 < self.num_parallel:
                total = wins_x + wins_o + draws
                if total > 0:
                    dr = 100 * draws / total
                    print(f"Ep {episode}/{self.num_episodes} | "
                          f"X:{100*wins_x/total:.1f}% O:{100*wins_o/total:.1f}% "
                          f"Draw:{dr:.1f}% | Eps:{epsilon:.3f}")
                    if dr > best_draw_rate:
                        best_draw_rate = dr
                        torch.save(self.policy_net.state_dict(), self.model_path)
                        print(f"  -> Saved! Best draw rate: {dr:.1f}%")
                    wins_x, wins_o, draws = 0, 0, 0

        torch.save(self.policy_net.state_dict(), self.model_path)
        print(f"\nDone! Best draw rate: {best_draw_rate:.1f}%")


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    trainer = GPUTrainer(device)
    trainer.train()
