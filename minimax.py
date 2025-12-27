def available_actions(board):
    return [i for i in range(9) if board[i] == 0]

def check_winner(board):
    combos = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6)
    ]
    for combo in combos:
        if board[combo[0]] == board[combo[1]] == board[combo[2]] != 0:
            return board[combo[0]]
    return 0

def minimax(board, player, maximizing):
    """Minimax algorithm for perfect Tic-Tac-Toe play."""
    winner = check_winner(board)
    if winner == 1:
        return 1, None
    elif winner == -1:
        return -1, None
    elif not available_actions(board):
        return 0, None

    if maximizing:
        best_score = -float('inf')
        best_action = None
        for action in available_actions(board):
            board[action] = player
            score, _ = minimax(board, -player, False)
            board[action] = 0
            if score > best_score:
                best_score = score
                best_action = action
        return best_score, best_action
    else:
        best_score = float('inf')
        best_action = None
        for action in available_actions(board):
            board[action] = player
            score, _ = minimax(board, -player, True)
            board[action] = 0
            if score < best_score:
                best_score = score
                best_action = action
        return best_score, best_action

# Precompute lookup table for all board states
_minimax_cache = {}

def _board_to_key(board, player):
    return (tuple(board), player)

def _build_cache():
    """Build cache for all possible board states."""
    def generate_states(board, player):
        key = _board_to_key(board, player)
        if key in _minimax_cache:
            return

        if check_winner(board) != 0 or not available_actions(board):
            return

        _, action = minimax(board.copy(), player, player == 1)
        _minimax_cache[key] = action

        # Generate next states
        for a in available_actions(board):
            new_board = board.copy()
            new_board[a] = player
            generate_states(new_board, -player)

    generate_states([0]*9, 1)
    generate_states([0]*9, -1)

# Build cache on import
_build_cache()

def get_minimax_action(board, player):
    """Get the best action for a player using cached minimax."""
    key = _board_to_key(list(board), player)
    if key in _minimax_cache:
        return _minimax_cache[key]
    # Fallback to computation (shouldn't happen)
    _, action = minimax(list(board), player, player == 1)
    return action
