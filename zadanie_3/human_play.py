from player import MinimaxPlayer, HumanPlayer
from simulator import play_game


def get_depth():
    while True:
        try:
            depth = int(input("Wybierz głębokość przeszukiwania MiniMax (1-9): "))
            if 1 <= depth <= 9:
                return depth
            print("Podaj liczbę z przedziału od 1 do 9.")
        except ValueError:
            print("Niepoprawna wartość. Wpisz liczbę całkowitą.")


def get_human_symbol():
    while True:
        choice = input("Czy chcesz zaczynać grę'? (t/n): ").strip().lower()
        if choice in ("t", "tak"):
            return "O"
        if choice in ("n", "nie"):
            return "X"
        print("Wpisz 't' (tak) lub 'n' (nie).")


def main():
    print("=== KÓŁKO I KRZYŻYK: CZŁOWIEK VS MINIMAX ===")
    depth = get_depth()
    human_symbol = get_human_symbol()

    print("\nNumeracja pól na planszy:")
    print(" 1 | 2 | 3 \n---+---+---\n 4 | 5 | 6 \n---+---+---\n 7 | 8 | 9 \n")

    if human_symbol == "O":
        player_o = HumanPlayer("O")
        player_x = MinimaxPlayer("X", max_depth=depth)
    else:
        player_o = MinimaxPlayer("O", max_depth=depth)
        player_x = HumanPlayer("X")

    play_game(player_o, player_x, verbose=True, delay=0)


if __name__ == "__main__":
    main()
