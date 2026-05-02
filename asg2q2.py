import heapq
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ═══════════════════════════════════════════════════════════
#  PUZZLE SETUP
#  0 represents the blank tile
# ═══════════════════════════════════════════════════════════
INITIAL = (2, 7, 0,
           4, 1, 6,
           8, 3, 5)

GOAL    = (7, 6, 5,
           8, 0, 4,
           1, 2, 3)

# Pre-compute goal positions for Manhattan distance
GOAL_POS = {GOAL[i]: (i // 3, i % 3) for i in range(9)}

# ═══════════════════════════════════════════════════════════
#  HEURISTIC — Manhattan Distance
# ═══════════════════════════════════════════════════════════
def manhattan(state):
    dist = 0
    for i, tile in enumerate(state):
        if tile == 0:
            continue
        r, c = i // 3, i % 3
        gr, gc = GOAL_POS[tile]
        dist += abs(r - gr) + abs(c - gc)
    return dist

# ═══════════════════════════════════════════════════════════
#  MOVE GENERATION
# ═══════════════════════════════════════════════════════════
MOVES = {
    0: [1, 3],       1: [0, 2, 4],    2: [1, 5],
    3: [0, 4, 6],    4: [1, 3, 5, 7], 5: [2, 4, 8],
    6: [3, 7],       7: [4, 6, 8],    8: [5, 7]
}

def get_neighbors(state):
    blank = state.index(0)
    neighbors = []
    for swap in MOVES[blank]:
        lst = list(state)
        lst[blank], lst[swap] = lst[swap], lst[blank]
        direction = _move_label(blank, swap)
        neighbors.append((tuple(lst), direction))
    return neighbors

def _move_label(blank, swap):
    diff = swap - blank
    return {-3: 'UP', 3: 'DOWN', -1: 'LEFT', 1: 'RIGHT'}[diff]

# ═══════════════════════════════════════════════════════════
#  A* SEARCH
# ═══════════════════════════════════════════════════════════
def astar(initial, goal):
    h0 = manhattan(initial)
    # (f, g, state, path)
    # path = list of (state, move_label, g, h, f)
    open_list = [(h0, 0, initial, [(initial, 'START', 0, h0, h0)])]
    visited = {}
    nodes_expanded = 0

    while open_list:
        f, g, state, path = heapq.heappop(open_list)

        if state in visited:
            continue
        visited[state] = g
        nodes_expanded += 1

        if state == goal:
            return path, nodes_expanded

        for neighbor, direction in get_neighbors(state):
            if neighbor not in visited:
                new_g = g + 1
                new_h = manhattan(neighbor)
                new_f = new_g + new_h
                heapq.heappush(open_list,
                    (new_f, new_g, neighbor,
                     path + [(neighbor, direction, new_g, new_h, new_f)]))

    return None, nodes_expanded

# ═══════════════════════════════════════════════════════════
#  SOLVE
# ═══════════════════════════════════════════════════════════
solution_path, nodes_expanded = astar(INITIAL, GOAL)

if solution_path is None:
    print("No solution found!")
    exit()

total_moves = len(solution_path) - 1  # subtract initial state

# ═══════════════════════════════════════════════════════════
#  PRINT RESULTS
# ═══════════════════════════════════════════════════════════
def print_state(state, label=""):
    if label:
        print(f"  {label}")
    for row in range(3):
        row_vals = []
        for col in range(3):
            v = state[row*3+col]
            row_vals.append('_' if v == 0 else str(v))
        print("  | " + " | ".join(row_vals) + " |")
    print()

print("=" * 60)
print("  8-PUZZLE — A* SEARCH SOLUTION")
print("=" * 60)
print()
print_state(INITIAL, "Initial State:")
print_state(GOAL,    "Goal State:")

print(f"  ✓ Solution found!")
print(f"  Total moves g(n)     = {total_moves}")
print(f"  Nodes expanded       = {nodes_expanded}")
print(f"  Initial h(n)         = {manhattan(INITIAL)}")
print()

# ───────────────────────────────────────────────────────────
# Full solution path
# ───────────────────────────────────────────────────────────
print("=" * 60)
print("  FULL SOLUTION PATH")
print("=" * 60)
for step_num, (state, move, g, h, f) in enumerate(solution_path):
    marker = " ← GOAL" if state == GOAL else ""
    print(f"\n  Step {step_num}  |  Move: {move:5s}  |  g={g}  h={h}  f={f}{marker}")
    print_state(state)

# ───────────────────────────────────────────────────────────
# Manual trace up to g(n) = 3
# ───────────────────────────────────────────────────────────
print("=" * 60)
print("  MANUAL TRACE (steps where g(n) ≤ 3)")
print("=" * 60)
print()
print("  The A* algorithm evaluates f(n) = g(n) + h(n)")
print("  g(n) = cost so far (number of moves)")
print("  h(n) = Manhattan distance heuristic")
print()

for step_num, (state, move, g, h, f) in enumerate(solution_path):
    if g > 3:
        break
    print(f"  ┌── g(n)={g} ────────────────────────────────")
    if step_num == 0:
        print(f"  │  State: Initial")
    else:
        print(f"  │  Move: Blank slides {move}")
    print(f"  │  h(n) = {h}  (Manhattan distance to goal)")
    print(f"  │  f(n) = g({g}) + h({h}) = {f}")
    print(f"  │")

    # Show board
    for row in range(3):
        row_vals = []
        for col in range(3):
            v = state[row*3+col]
            row_vals.append(' _' if v == 0 else f' {v}')
        print("  │  |" + "|".join(row_vals) + " |")

    # Show Manhattan contribution per tile
    print(f"  │")
    print(f"  │  Manhattan breakdown:")
    total_md = 0
    for i, tile in enumerate(state):
        if tile == 0:
            continue
        r, c = i // 3, i % 3
        gr, gc = GOAL_POS[tile]
        md = abs(r-gr) + abs(c-gc)
        total_md += md
        if md > 0:
            print(f"  │    Tile {tile}: at ({r},{c}) → goal ({gr},{gc})  dist={md}")
    print(f"  │    Total h(n) = {total_md}")
    print()

print()
print("=" * 60)
print("  FINDINGS")
print("=" * 60)
print(f"""
  1. Total moves to reach goal: g(n) = {total_moves}

  2. A* always expands the node with the lowest f(n)=g(n)+h(n),
     which guarantees finding the OPTIMAL (shortest) path.

  3. Manhattan distance is an ADMISSIBLE heuristic — it never
     overestimates the true cost, because each tile needs at
     least that many moves to reach its goal position.

  4. Manual trace (g=0 to g=3):
     - g=0: f = 0 + {solution_path[0][3]} = {solution_path[0][4]}  (initial state)
     - g=1: f = 1 + {solution_path[1][3]} = {solution_path[1][4]}  (after {solution_path[1][1]})
     - g=2: f = 2 + {solution_path[2][3]} = {solution_path[2][4]}  (after {solution_path[2][1]})
     - g=3: f = 3 + {solution_path[3][3]} = {solution_path[3][4]}  (after {solution_path[3][1]})

  5. The f(n) value {'increases' if solution_path[3][4] >= solution_path[0][4] else 'stays flat or decreases'}
     over early steps — typical for A* as g rises
     but h drops as we get closer to the goal.
""")

# ═══════════════════════════════════════════════════════════
#  VISUALISATION
# ═══════════════════════════════════════════════════════════
TILE_COLOURS = {
    1: '#4dabf7', 2: '#74c0fc', 3: '#a5d8ff',
    4: '#ffd43b', 5: '#ffe066', 6: '#ffec99',
    7: '#69db7c', 8: '#a9e34b', 0: '#1a1a2e'
}

def draw_board(ax, state, title, subtitle="", highlight=False):
    ax.set_facecolor('#0d0d1a')
    ax.set_xlim(0, 3); ax.set_ylim(0, 3)
    ax.set_aspect('equal')
    ax.axis('off')
    border_col = '#ffd93d' if highlight else '#334'
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i, tile in enumerate(state):
        row, col = i // 3, i % 3
        y = 2 - row  # flip so row 0 is at top
        colour = TILE_COLOURS.get(tile, '#333')
        rect = patches.FancyBboxPatch(
            (col + 0.05, y + 0.05), 0.90, 0.90,
            boxstyle="round,pad=0.05",
            facecolor=colour,
            edgecolor='#ffffff' if tile != 0 else '#333355',
            linewidth=1.5
        )
        ax.add_patch(rect)
        if tile != 0:
            ax.text(col + 0.5, y + 0.5, str(tile),
                    ha='center', va='center',
                    fontsize=18, fontweight='bold',
                    color='#0d0d1a', fontfamily='monospace')

    ax.set_title(title, color='white', fontsize=8,
                 pad=4, fontfamily='monospace')
    if subtitle:
        ax.text(1.5, -0.15, subtitle, ha='center', va='top',
                color='#aaaacc', fontsize=7, fontfamily='monospace',
                transform=ax.transAxes)

# ── Figure layout ──────────────────────────────────────────
# Row 1: Initial → Step1 → Step2 → Step3 → ... → Goal
# Row 2: Manual trace detail (g=0 to g=3 with f values)

n_show = min(len(solution_path), 8)  # show up to 8 states in top row
fig = plt.figure(figsize=(max(18, n_show*2.5), 10))
fig.patch.set_facecolor('#0d0d1a')

fig.suptitle(f"8-Puzzle — A* Search  |  Total Moves: {total_moves}  |  Initial h={manhattan(INITIAL)}",
             color='white', fontsize=13, fontweight='bold', y=0.98)

# ── Top row: solution path ─────────────────────────────────
for idx in range(n_show):
    state, move, g, h, f = solution_path[idx]
    ax = fig.add_subplot(2, n_show, idx + 1)
    is_goal = (state == GOAL)
    label = f"Step {idx}\n{'GOAL ✓' if is_goal else move}"
    subtitle = f"g={g} h={h} f={f}"
    draw_board(ax, state, label, subtitle, highlight=is_goal)
    if idx < n_show - 1 and idx < len(solution_path) - 1:
        ax.annotate('', xy=(1.12, 0.5), xytext=(1.0, 0.5),
                    xycoords='axes fraction', textcoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='#ffd93d', lw=2))

if len(solution_path) > n_show:
    ax_note = fig.add_subplot(2, n_show, n_show)
    ax_note.set_facecolor('#0d0d1a')
    ax_note.axis('off')
    ax_note.text(0.5, 0.5,
                 f"...{len(solution_path)-n_show} more\nsteps\nto goal",
                 ha='center', va='center', color='#aaaacc',
                 fontsize=9, fontfamily='monospace')

# ── Bottom row: manual trace g=0 to g=3 ───────────────────
for idx in range(min(4, len(solution_path))):
    state, move, g, h, f = solution_path[idx]
    ax = fig.add_subplot(2, n_show, n_show + idx + 1)

    draw_board(ax, state, f"g(n)={g}  Manual Trace",
               f"f={g}+{h}={f}", highlight=(g==0))

    # Annotate f values clearly
    ax.text(1.5, 3.35,
            f"f(n) = g({g}) + h({h}) = {f}",
            ha='center', va='bottom',
            color='#ffd93d', fontsize=7.5,
            fontfamily='monospace',
            transform=ax.transAxes if False else ax.transData)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('8puzzle_astar.png', dpi=150,
            bbox_inches='tight', facecolor='#0d0d1a')
plt.show()
print("\n✓ Saved: 8puzzle_astar.png")
