"""Test trained model against perfect minimax player."""
import torch
from model import DQN
from minimax import get_minimax_action, check_winner
import os


def test_model(model_path, device, num_games=10000, max_losses=200):
    """Test model by playing against minimax. Early exit after max_losses."""
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    model = DQN(device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    results = {'ai_wins': 0, 'minimax_wins': 0, 'draws': 0}
    early_exit = False

    # Test AI as X (first player) against minimax
    for _ in range(num_games // 2):
        result = play_game(model, device, ai_plays_first=True)
        if result == 1:
            results['ai_wins'] += 1
        elif result == -1:
            results['minimax_wins'] += 1
            if results['minimax_wins'] >= max_losses:
                early_exit = True
                break
        else:
            results['draws'] += 1

    # Test AI as O (second player) against minimax
    if not early_exit:
        for _ in range(num_games // 2):
            result = play_game(model, device, ai_plays_first=False)
            if result == 1:
                results['ai_wins'] += 1
            elif result == -1:
                results['minimax_wins'] += 1
                if results['minimax_wins'] >= max_losses:
                    early_exit = True
                    break
            else:
                results['draws'] += 1

    total = sum(results.values())
    print(f"Results: Wins:{results['ai_wins']} Losses:{results['minimax_wins']} Draws:{results['draws']}" +
          (" [EARLY EXIT]" if early_exit else " [PERFECT]" if results['minimax_wins'] == 0 else ""))

    return results


def play_game(model, device, ai_plays_first=True):
    """Play one game between AI and minimax. Returns 1 if AI wins, -1 if minimax wins, 0 for draw."""
    board = [0] * 9
    ai_player = 1 if ai_plays_first else -1
    minimax_player = -ai_player
    current_player = 1  # X always starts

    while True:
        available = [i for i in range(9) if board[i] == 0]
        if not available:
            return 0  # Draw

        if current_player == ai_player:
            # AI's turn
            action = get_ai_action(model, board, ai_player, device)
        else:
            # Minimax's turn
            action = get_minimax_action(board, current_player)

        board[action] = current_player

        # Check winner
        winner = check_winner(board)
        if winner != 0:
            if winner == ai_player:
                return 1  # AI wins
            else:
                return -1  # Minimax wins

        current_player = -current_player


def get_ai_action(model, board, player, device):
    """Get AI's action using the trained model."""
    # Normalize board from AI's perspective
    normalized = [cell * player for cell in board]
    state = torch.FloatTensor(normalized).to(device)

    with torch.no_grad():
        q_values = model(state)
        # Mask invalid moves
        for i in range(9):
            if board[i] != 0:
                q_values[i] = -float('inf')
        return torch.argmax(q_values).item()


def test_all_positions(model_path, device):
    """Test AI response from every possible board position."""
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return

    model = DQN(device).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print("\nTesting all reachable positions...")

    total_positions = 0
    optimal_moves = 0
    suboptimal_moves = 0
    errors = []

    def test_position(board, player):
        nonlocal total_positions, optimal_moves, suboptimal_moves

        winner = check_winner(board)
        if winner != 0:
            return
        available = [i for i in range(9) if board[i] == 0]
        if not available:
            return

        total_positions += 1

        # Get AI's move
        ai_action = get_ai_action(model, board, player, device)

        # Get minimax's move (optimal)
        minimax_action = get_minimax_action(board, player)

        # Check if AI's move is optimal
        # Play out both moves and compare outcomes
        if ai_action == minimax_action:
            optimal_moves += 1
        else:
            # Check if AI's move leads to same outcome as minimax
            ai_outcome = simulate_outcome(board.copy(), ai_action, player)
            mm_outcome = simulate_outcome(board.copy(), minimax_action, player)

            if ai_outcome >= mm_outcome:  # AI's move is equally good or better
                optimal_moves += 1
            else:
                suboptimal_moves += 1
                if len(errors) < 10:  # Store first 10 errors
                    errors.append({
                        'board': board.copy(),
                        'player': player,
                        'ai_move': ai_action,
                        'minimax_move': minimax_action
                    })

        # Recurse into all possible next positions
        for action in available:
            new_board = board.copy()
            new_board[action] = player
            test_position(new_board, -player)

    # Start from empty board
    test_position([0]*9, 1)

    print(f"\nPositions tested: {total_positions}")
    print(f"Optimal moves:    {optimal_moves} ({100*optimal_moves/total_positions:.2f}%)")
    print(f"Suboptimal moves: {suboptimal_moves} ({100*suboptimal_moves/total_positions:.2f}%)")

    if errors:
        print(f"\nFirst {len(errors)} suboptimal positions:")
        for e in errors:
            print(f"  Board: {e['board']}, Player: {e['player']}")
            print(f"  AI chose: {e['ai_move']}, Minimax: {e['minimax_move']}")


def simulate_outcome(board, action, player):
    """Simulate game from position with given action, both players play optimally after."""
    board[action] = player

    winner = check_winner(board)
    if winner != 0:
        return 1 if winner == player else -1

    available = [i for i in range(9) if board[i] == 0]
    if not available:
        return 0  # Draw

    # Opponent plays optimally
    opponent = -player
    opp_action = get_minimax_action(board, opponent)
    board[opp_action] = opponent

    winner = check_winner(board)
    if winner != 0:
        return 1 if winner == player else -1

    available = [i for i in range(9) if board[i] == 0]
    if not available:
        return 0

    # Continue with both playing optimally
    current = player
    while True:
        available = [i for i in range(9) if board[i] == 0]
        if not available:
            return 0

        action = get_minimax_action(board, current)
        board[action] = current

        winner = check_winner(board)
        if winner != 0:
            return 1 if winner == player else -1

        current = -current


if __name__ == "__main__":
    import sys
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Parse command line arg for version filter
    version_filter = sys.argv[1] if len(sys.argv) > 1 else None

    models = [
        ('v3', 'tic_tac_toe_model_v3.pth', 'Self-Play RL'),
        ('v2', 'tic_tac_toe_model_v2.pth', 'Supervised'),
    ]

    for version, path, desc in models:
        if version_filter and version != version_filter:
            continue
        if not os.path.exists(path):
            continue
        print(f"Testing {version} ({desc}):", end=" ")
        test_model(path, device)
