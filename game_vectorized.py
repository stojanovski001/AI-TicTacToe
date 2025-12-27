"""Vectorized Tic-Tac-Toe for GPU-accelerated parallel games."""
import torch


class VectorizedTicTacToe:
    """Run many Tic-Tac-Toe games in parallel on GPU."""

    # Winning combinations as tensor indices
    WIN_PATTERNS = torch.tensor([
        [0, 1, 2], [3, 4, 5], [6, 7, 8],  # rows
        [0, 3, 6], [1, 4, 7], [2, 5, 8],  # cols
        [0, 4, 8], [2, 4, 6]              # diagonals
    ])

    def __init__(self, num_games, device):
        self.num_games = num_games
        self.device = device
        self.win_patterns = self.WIN_PATTERNS.to(device)
        self.reset()

    def reset(self):
        """Reset all games."""
        self.boards = torch.zeros(self.num_games, 9, device=self.device)
        self.done = torch.zeros(self.num_games, dtype=torch.bool, device=self.device)
        self.winners = torch.zeros(self.num_games, device=self.device)
        self.current_player = torch.ones(self.num_games, device=self.device)  # 1 = X, -1 = O
        return self.boards.clone()

    def get_available_mask(self):
        """Return mask of available moves (1 = available, 0 = taken)."""
        return (self.boards == 0).float()

    def step(self, actions):
        """
        Execute actions for all games.
        actions: tensor of shape (num_games,) with action indices 0-8
        Returns: rewards, done flags
        """
        # Only apply actions to non-done games
        active = ~self.done

        # Place pieces
        batch_indices = torch.arange(self.num_games, device=self.device)
        self.boards[batch_indices[active], actions[active].long()] = self.current_player[active]

        # Check for winners
        for pattern in self.win_patterns:
            line_sum = self.boards[:, pattern].sum(dim=1)
            # X wins if sum == 3, O wins if sum == -3
            x_wins = (line_sum == 3) & active & ~self.done
            o_wins = (line_sum == -3) & active & ~self.done
            self.winners[x_wins] = 1
            self.winners[o_wins] = -1
            self.done[x_wins | o_wins] = True

        # Check for draws (board full, no winner)
        board_full = (self.boards != 0).all(dim=1)
        new_draws = board_full & ~self.done & active
        self.done[new_draws] = True
        # winners stays 0 for draws

        # Switch players for non-done games
        self.current_player[~self.done] *= -1

        return self.done.clone(), self.winners.clone()

    def get_normalized_boards(self):
        """Return boards normalized to current player's perspective."""
        return self.boards * self.current_player.unsqueeze(1)
