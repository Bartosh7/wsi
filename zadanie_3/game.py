class TicTacToe:

    #  0 | 1 | 2
    # ---+---+---
    #  3 | 4 | 5
    # ---+---+---
    #  6 | 7 | 8
    #

    WIN_LINES = [
        (0, 1, 2),
        (3, 4, 5),
        (6, 7, 8),
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
        (0, 4, 8),
        (2, 4, 6),
    ]

    def __init__(self, board=None, current_player="O"):
        self.board = board.copy() if board else [" "] * 9
        self.current_player = current_player

    def get_available_moves(self):
        return [i for i, cell in enumerate(self.board) if cell == " "]

    def make_move(self, move):
        if self.board[move] != " ":
            raise ValueError(f"Pole {move} jest już zajęte!")
        new_board = self.board.copy()
        new_board[move] = self.current_player
        next_player = "X" if self.current_player == "O" else "O"
        return TicTacToe(new_board, next_player)

    def get_winner(self):
        for a, b, c in self.WIN_LINES:
            if self.board[a] != " " and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return None

    def is_terminal(self):
        return self.get_winner() is not None or " " not in self.board

    def display(self):
        b = self.board
        print(f" {b[0]} | {b[1]} | {b[2]}")
        print("---+---+---")
        print(f" {b[3]} | {b[4]} | {b[5]}")
        print("---+---+---")
        print(f" {b[6]} | {b[7]} | {b[8]}\n")
