"""Train AI to imitate perfect minimax play using supervised learning."""
import torch
import torch.nn as nn
import torch.optim as optim
from model import DQN
from minimax import get_minimax_action, available_actions, check_winner
import random

def generate_all_states():
    """Generate all possible board states and the optimal move for each."""
    training_data = []

    def explore(board, player):
        if check_winner(board) != 0 or not available_actions(board):
            return

        # Get optimal move from minimax
        optimal_action = get_minimax_action(board, player)
        if optimal_action is not None:
            training_data.append((board.copy(), player, optimal_action))

        # Explore all possible next states
        for action in available_actions(board):
            new_board = board.copy()
            new_board[action] = player
            explore(new_board, -player)

    explore([0]*9, 1)  # Start as X
    return training_data

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Generate training data
    print("Generating all game states...")
    data = generate_all_states()
    print(f"Generated {len(data)} training examples")

    # Create model
    model = DQN(device).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Training
    epochs = 1000
    batch_size = 256

    for epoch in range(epochs):
        random.shuffle(data)
        total_loss = 0
        correct = 0
        total = 0

        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]

            # Prepare batch - normalize board for player perspective
            states = []
            targets = []
            for board, player, action in batch:
                # Normalize: always represent from current player's perspective
                normalized = [cell * player for cell in board]
                states.append(normalized)
                targets.append(action)

            states = torch.FloatTensor(states).to(device)
            targets = torch.LongTensor(targets).to(device)

            # Forward pass
            outputs = model(states)
            loss = criterion(outputs, targets)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Calculate accuracy
            _, predicted = outputs.max(1)
            correct += (predicted == targets).sum().item()
            total += len(targets)

        if (epoch + 1) % 100 == 0:
            acc = 100 * correct / total
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.4f} | Accuracy: {acc:.1f}%")

    # Save model
    torch.save(model.state_dict(), 'tic_tac_toe_model_v2.pth')
    print("Training complete! Model saved to tic_tac_toe_model_v2.pth")

    return model

if __name__ == "__main__":
    train()
