import math
import random
from abc import ABC, abstractmethod


class Player(ABC):
    def __init__(self, symbol):
        self.symbol = symbol

    @abstractmethod
    def choose_move(self, game):
        pass


class MinimaxPlayer(Player):

    CELL_WEIGHTS = [3, 2, 3, 2, 4, 2, 3, 2, 3]

    def __init__(self, symbol, max_depth=9):
        super().__init__(symbol)
        self.opponent = "X" if symbol == "O" else "O"
        self.max_depth = max_depth
        self.nodes_visited = 0

    def evaluate(self, game, depth_remaining):
        winner = game.get_winner()
        if winner == self.symbol:
            return 100 + depth_remaining
        if winner == self.opponent:
            return -100 - depth_remaining
        if game.is_terminal():
            return 0

        score = 0
        for i, cell in enumerate(game.board):
            if cell == self.symbol:
                score += self.CELL_WEIGHTS[i]
            elif cell == self.opponent:
                score -= self.CELL_WEIGHTS[i]
        return score

    def minimax(self, game, depth, is_my_turn):
        self.nodes_visited += 1
        if game.is_terminal() or depth == 0:
            return self.evaluate(game, depth)

        if is_my_turn:
            best_val = -math.inf
            for move in game.get_available_moves():
                val = self.minimax(game.make_move(move), depth - 1, is_my_turn=False)
                best_val = max(best_val, val)
            return best_val
        else:
            best_val = math.inf
            for move in game.get_available_moves():
                val = self.minimax(game.make_move(move), depth - 1, is_my_turn=True)
                best_val = min(best_val, val)
            return best_val

    def choose_move(self, game):
        best_val = -math.inf
        best_moves = []

        for move in game.get_available_moves():
            val = self.minimax(
                game.make_move(move), self.max_depth - 1, is_my_turn=False
            )

            if val > best_val:
                best_val = val
                best_moves = [move]
            elif val == best_val:
                best_moves.append(move)

        return random.choice(best_moves)


class RandomPlayer(Player):
    def __init__(self, symbol):
        super().__init__(symbol)

    def choose_move(self, game):
        return random.choice(game.get_available_moves())


class HumanPlayer(Player):
    def choose_move(self, game):
        available = game.get_available_moves()
        available_human = [m + 1 for m in available]

        while True:
            try:
                choice = int(
                    input(
                        f"Twój ruch ({self.symbol}). Wybierz pole {available_human}: "
                    )
                )
                move = choice - 1
                if move in available:
                    return move
                print("To pole jest zajęte lub poza zakresem. Spróbuj ponownie.")
            except ValueError:
                print("Wpisz poprawną liczbę od 1 do 9.")
