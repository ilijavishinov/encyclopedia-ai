"""Monte Carlo tree search for tic-tac-toe.

Searches one position with random playouts and the UCT rule, shows where the simulations went, and
checks the chosen move against perfect play.
"""
import matplotlib.pyplot as plt
import numpy as np

# --- knobs (same as on the page) ---------------------------------------
BOARD = "X.. ... ..."  # the position, row by row: X, O or . (X starts; the player to move is computed)
ITERATIONS = 800       # simulations per move, 5 to 5000
C = 1.41               # exploration constant, 0 to 3
SEED = 1

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
rng = np.random.default_rng(SEED)


def winner(board):
    """'X' or 'O', 'draw' when the board is full, None while the game goes on."""
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None if "." in board else "draw"


def play(board, move, player):
    return board[:move] + player + board[move + 1:]


def empty_squares(board):
    return [i for i, mark in enumerate(board) if mark == "."]


def other(player):
    return "O" if player == "X" else "X"


class Node:
    def __init__(self, board, player, move=None, parent=None):
        self.board, self.move, self.parent = board, move, parent
        self.player = player                  # the player who made the move that led here
        self.children, self.visits, self.wins = [], 0, 0.0
        self.untried = [] if winner(board) else list(rng.permutation(empty_squares(board)))

    def uct(self):
        """Average result so far + a bonus for moves that were tried rarely."""
        return self.wins / self.visits + C * np.sqrt(np.log(self.parent.visits) / self.visits)


def search(board, player):
    root, history, depth = Node(board, other(player)), [], 0
    for _ in range(ITERATIONS):
        node, d = root, 0
        while not node.untried and node.children:            # 1. select the most promising branch
            node, d = max(node.children, key=Node.uct), d + 1
        if node.untried:                                     # 2. expand it by one new move
            move, mover = int(node.untried.pop()), other(node.player)
            node.children.append(Node(play(node.board, move, mover), mover, move, node))
            node, d = node.children[-1], d + 1
        state, mover = node.board, other(node.player)        # 3. simulate: random moves to the end
        while not winner(state):
            squares = empty_squares(state)
            state, mover = play(state, squares[int(rng.random() * len(squares))], mover), other(mover)
        result = winner(state)
        while node:                                          # 4. backpropagate the result
            node.visits += 1
            node.wins += 0.5 if result == "draw" else float(result == node.player)
            node = node.parent
        depth = max(depth, d)
        history.append({child.move: child.visits for child in root.children})
    return root, history, depth


def perfect_result(board, player, known={}):
    """Result for `player` (to move) if both sides play perfectly: 1 win, 0 draw, -1 loss."""
    if board not in known:
        w = winner(board)
        known[board] = (0 if w == "draw" else -1) if w else max(
            -perfect_result(play(board, m, player), other(player)) for m in empty_squares(board))
    return known[board]


# --- compute ------------------------------------------------------------
board = BOARD.replace(" ", "")
player = "X" if board.count("X") == board.count("O") else "O"
root, history, depth = search(board, player)
children = sorted(root.children, key=lambda child: child.move)
best = max(children, key=lambda child: child.visits)

# --- draw ---------------------------------------------------------------
fig, ax = plt.subplot_mosaic([["board", "bars"], ["board", "growth"]], figsize=(11, 5.5),
                             layout="constrained")
visits = np.zeros(9)
for child in children:
    visits[child.move] = child.visits
ax["board"].imshow(visits.reshape(3, 3), cmap="YlOrBr", vmin=0, vmax=1.7 * visits.max())
for i, mark in enumerate(board):
    r, c = divmod(i, 3)
    if mark != ".":
        ax["board"].text(c, r, mark, ha="center", va="center", fontsize=48, weight="bold",
                         color="C0" if mark == "X" else "C1")
    else:
        ax["board"].text(c, r, f"{visits[i]:.0f}", ha="center", va="center", fontsize=14)
for edge in (0.5, 1.5):
    ax["board"].axhline(edge, color="k", lw=3)
    ax["board"].axvline(edge, color="k", lw=3)
ax["board"].set(title=f"{player} to move: simulations per square", xticks=[], yticks=[])
ax["board"].grid(False)

for child in children:
    chosen = child is best
    ax["bars"].bar(child.move + 1, child.visits, 0.7, color="C1" if chosen else "C3")
    ax["bars"].text(child.move + 1, child.visits, f"{child.wins / child.visits:.0%}",
                    ha="center", va="bottom", fontsize=9)
    share = [h.get(child.move, 0) / (i + 1) for i, h in enumerate(history)]
    ax["growth"].plot(share, color="C1" if chosen else "0.65", lw=2.5 if chosen else 1,
                      label=f"square {child.move + 1} (chosen)" if chosen else None)
ax["bars"].set(title="visits per move, with average result (win 1, draw ½)", xlabel="square",
               xticks=range(1, 10), xlim=(0.4, 9.6))
ax["bars"].margins(y=0.15)
ax["growth"].set(title="share of the simulations per move", xlabel="iteration",
                 ylim=(0, max(0.5, best.visits / ITERATIONS + 0.1)))
ax["growth"].legend(loc="upper right")

print(f"{player} to move, {root.visits} simulations, deepest branch {depth} moves")
for child in sorted(children, key=lambda child: -child.visits):
    truth = {1: "win", 0: "draw", -1: "loss"}[-perfect_result(child.board, other(player))]
    print(f"square {child.move + 1}  visits {child.visits:>4}  average result {child.wins / child.visits:.0%}"
          f"   with perfect play: {truth}" + ("   <- chosen" if child is best else ""))
plt.show()
