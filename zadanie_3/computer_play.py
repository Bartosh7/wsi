import csv
import random
import time

from matplotlib.pylab import choice
from player import MinimaxPlayer, RandomPlayer
from simulator import play_game


def play_series(minimax_symbol, depth, opponent_constructor, num_games):
    opponent_symbol = "X" if minimax_symbol == "O" else "O"
    wins = 0
    draws = 0
    losses = 0
    total_nodes = 0

    for _ in range(num_games):
        tested_minimax = MinimaxPlayer(minimax_symbol, max_depth=depth)
        opponent = opponent_constructor(opponent_symbol)

        if minimax_symbol == "O":
            winner = play_game(tested_minimax, opponent, verbose=False)
        else:
            winner = play_game(opponent, tested_minimax, verbose=False)

        if winner == minimax_symbol:
            wins += 1
        elif winner == "DRAW":
            draws += 1
        else:
            losses += 1

        total_nodes += tested_minimax.nodes_visited

    return wins, draws, losses, total_nodes


def run_experiment(name, opponent_constructor, depths, games=100):
    half_games = games // 2

    print(f"\n*Kółko ZAWSZE zaczyna!*")
    print(f"\n=== {name} ({half_games} jako O + {half_games} jako X) ===")
    print(
        f"{'d':<3} | {'Jako O (W/R/P)':<15} | {'Jako X (W/R/P)':<15} | {'Razem (W/R/P)':<15} | {'Węzły':<9} | {'Czas [s]'}"
    )
    print("-" * 76)

    results = []
    for depth in depths:
        start_time = time.time()
        wins_o, draws_o, losses_o, nodes_o = play_series(
            "O", depth, opponent_constructor, half_games
        )
        wins_x, draws_x, losses_x, nodes_x = play_series(
            "X", depth, opponent_constructor, half_games
        )
        elapsed_time = round(time.time() - start_time, 2)

        avg_nodes = round((nodes_o + nodes_x) / (half_games * 2), 1)
        total_wins = wins_o + wins_x
        total_draws = draws_o + draws_x
        total_losses = losses_o + losses_x

        row = {
            "test": name,
            "d": depth,
            "O_W": wins_o,
            "O_R": draws_o,
            "O_P": losses_o,
            "X_W": wins_x,
            "X_R": draws_x,
            "X_P": losses_x,
            "W": total_wins,
            "R": total_draws,
            "P": total_losses,
            "wezly": avg_nodes,
            "czas": elapsed_time,
        }
        results.append(row)

        col_o = f"{wins_o}/{draws_o}/{losses_o}"
        col_x = f"{wins_x}/{draws_x}/{losses_x}"
        col_all = f"{total_wins}/{total_draws}/{total_losses}"
        print(
            f"{depth:<3} | {col_o:<15} | {col_x:<15} | {col_all:<15} | {avg_nodes:<9} | {elapsed_time}"
        )

    return results


def save_csv(rows, filename="zadanie_3/wyniki_minimax.csv"):
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter=",")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nZapisano wyniki do: {filename}")


def main():
    depths = [1, 2, 3, 4, 9]
    print("1 - Wizualizacja partii (Minimax vs Minimax)")
    print("2 - Testy: Minimax(d) vs Random -> CSV")
    print("3 - Testy: Minimax(d) vs Minimax(9) -> CSV")
    print("4 - Wszystkie testy (2 + 3) -> CSV")
    choice = input("Wybór [1-4]: ").strip()

    if choice == "1":
        d_o = int(input("Głębokość O: "))
        d_x = int(input("Głębokość X: "))
        play_game(
            MinimaxPlayer("O", d_o), MinimaxPlayer("X", d_x), verbose=True, delay=0.4
        )
        return

    games = int(input("Liczba gier testowych: "))
    results = []

    if choice in ("2", "4"):
        results += run_experiment(
            "Minimax vs Random", lambda s: RandomPlayer(s), depths, games
        )
    if choice in ("3", "4"):
        results += run_experiment(
            "Minimax vs Minimax(9)", lambda s: MinimaxPlayer(s, 9), depths, games
        )

    if results:
        save_csv(results)


if __name__ == "__main__":
    random.seed(42)
    main()
