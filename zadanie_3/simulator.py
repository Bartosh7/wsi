import time
from game import TicTacToe


def play_game(player_o, player_x, verbose=True, delay=0.5):
    game = TicTacToe(current_player="O")
    players = {"O": player_o, "X": player_x}
    turn = 1

    if verbose:
        print("=== NOWA PARTIA ===")
        game.display()

    while not game.is_terminal():
        active_player = players[game.current_player]
        move = active_player.choose_move(game)
        game = game.make_move(move)

        if verbose:
            print(f"Ruch {turn}: Gracz {active_player.symbol} -> pole {move+1}")
            game.display()
            if delay > 0:
                time.sleep(delay)

        turn += 1

    winner = game.get_winner()
    result = winner if winner is not None else "DRAW"

    if verbose:
        if result == "DRAW":
            print("Wynik końcowy: REMIS!\n")
        else:
            print(f"Wynik końcowy: Wygrywa gracz {result}!\n")

    return result
