# play.py
import torch
from game import TicTacToe

def print_board(board):
    symbols = {1: 'X', -1: 'O', 0: ' '}
    board_symbols = [symbols[x] for x in board]
    print(f"{board_symbols[0]} | {board_symbols[1]} | {board_symbols[2]}")
    print("---------")
    print(f"{board_symbols[3]} | {board_symbols[4]} | {board_symbols[5]}")
    print("---------")
    print(f"{board_symbols[6]} | {board_symbols[7]} | {board_symbols[8]}")
    print()

def play(model, device):
    model.to(device)  # Move the model to the device
    model.eval()      # Set model to evaluation mode
    game = TicTacToe()
    state = torch.FloatTensor(game.reset()).to(device)
    done = False

    print("Positions are numbered like a numpad:")
    print("7 | 8 | 9")
    print("---------")
    print("4 | 5 | 6")
    print("---------")
    print("1 | 2 | 3")
    print("\nYou are 'O' and the AI is 'X'. Good luck!\n")

    # Numpad mapping: user input -> board index
    # 7,8,9 -> 0,1,2 (top row)
    # 4,5,6 -> 3,4,5 (middle row)
    # 1,2,3 -> 6,7,8 (bottom row)
    numpad_to_board = {7: 0, 8: 1, 9: 2, 4: 3, 5: 4, 6: 5, 1: 6, 2: 7, 3: 8}

    while not done:
        # AI's turn
        with torch.no_grad():
            q_values = model(state)
            masked_q_values = q_values.clone()
            for i in range(9):
                if i not in game.available_actions():
                    masked_q_values[i] = -float('inf')
            action = torch.argmax(masked_q_values).item()

        _, reward, done = game.step(action, 1)
        print_board(game.board)
        if done:
            if reward == 1:
                print("AI wins!")
            else:
                print("It's a tie!")
            break

        # Human's turn
        valid_move = False
        while not valid_move:
            try:
                user_input = int(input("Your move (1-9 numpad): "))
                if user_input in numpad_to_board:
                    user_action = numpad_to_board[user_input]
                    if user_action in game.available_actions():
                        valid_move = True
                    else:
                        print("That spot is taken. Try again.")
                else:
                    print("Invalid input. Use 1-9 like a numpad.")
            except:
                print("Please enter a number 1-9.")
        _, reward, done = game.step(user_action, -1)
        state = torch.FloatTensor(game.board.copy()).to(device)
        print_board(game.board)
        if done:
            if reward == -1:
                print("You win!")
            else:
                print("It's a tie!")
            break
