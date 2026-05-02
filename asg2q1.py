import heapq
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

# ─────────────────────────────────────────────
# GRAPH & HEURISTICS
# ─────────────────────────────────────────────
graph = {
    'A': [('B', 30), ('C', 24)],
    'B': [('D', 20), ('E', 27)],
    'C': [('F', 19), ('I', 25)],
    'D': [('H', 20), ('E', 40)],
    'E': [('F', 18), ('H', 22)],
    'F': [('J', 24)],
    'H': [('G', 17)],
    'I': [('K', 18)],
    'J': [('L', 43)],
    'K': [('J', 16), ('L', 18)],
    'G': [('L', 43)],
    'L': []
}

heuristics = {
    'A': 95, 'B': 105, 'C': 65, 'D': 100, 'E': 72,
    'F': 45, 'G': 42, 'H': 70, 'I': 38, 'J': 15,
    'K': 17, 'L': 0
}

node_positions = {
    'A': (4, 8),  'B': (1, 6.5), 'C': (5.5, 7),
    'D': (1, 4.5),'E': (3.5, 6), 'F': (4.5, 5),
    'H': (3, 3),  'G': (6, 3),   'I': (7.5, 6),
    'J': (7, 4),  'K': (9, 5),   'L': (10, 3)
}

START, GOAL = 'A', 'L'

# ─────────────────────────────────────────────
# ALGORITHM 1 – HILL CLIMBING
# ─────────────────────────────────────────────
def hill_climbing(graph, heuristics, start, goal):
    current = start
    path = [current]
    visited = {current}
    order = [current]

    while current != goal:
        neighbors = graph.get(current, [])
        best, best_h = None, float('inf')

        for neighbor, _ in neighbors:
            if neighbor not in visited and heuristics[neighbor] < best_h:
                best_h = heuristics[neighbor]
                best = neighbor

        # Stuck at local minimum or dead end
        if best is None or best_h >= heuristics[current]:
            print(f"  ⚠ Hill Climbing stuck at '{current}' (local minimum)")
            return path, order, None  # no cost computed

        current = best
        path.append(current)
        visited.add(current)
        order.append(current)

    # Calculate actual cost along found path
    cost = _path_cost(graph, path)
    return path, order, cost

# ─────────────────────────────────────────────
# ALGORITHM 2 – BEST-FIRST SEARCH (Greedy)
# ─────────────────────────────────────────────
def best_first_search(graph, heuristics, start, goal):
    open_list = [(heuristics[start], start, [start])]
    visited = set()
    order = []

    while open_list:
        h, node, path = heapq.heappop(open_list)

        if node in visited:
            continue
        visited.add(node)
        order.append(node)

        if node == goal:
            cost = _path_cost(graph, path)
            return path, order, cost

        for neighbor, _ in graph.get(node, []):
            if neighbor not in visited:
                heapq.heappush(open_list,
                    (heuristics[neighbor], neighbor, path + [neighbor]))

    return None, order, None

# ─────────────────────────────────────────────
# ALGORITHM 3 – A*
# ─────────────────────────────────────────────
def astar(graph, heuristics, start, goal):
    open_list = [(heuristics[start], 0, start, [start])]
    visited = {}
    order = []

    while open_list:
        f, g, node, path = heapq.heappop(open_list)

        if node in visited:
            continue
        visited[node] = g
        order.append(node)

        if node == goal:
            return path, order, g

        for neighbor, cost in graph.get(node, []):
            if neighbor not in visited:
                new_g = g + cost
                new_f = new_g + heuristics[neighbor]
                heapq.heappush(open_list,
                    (new_f, new_g, neighbor, path + [neighbor]))

    return None, order, None

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def _path_cost(graph, path):
    cost = 0
    edge_map = {(u, v): w for u, nbrs in graph.items() for v, w in nbrs}
    for i in range(len(path) - 1):
        cost += edge_map.get((path[i], path[i+1]), 0)
    return cost

def print_results(name, path, order, cost):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  Search order : {' → '.join(order)}")
    if path:
        print(f"  Path found   : {' → '.join(path)}")
        print(f"  Total cost   : {cost} km")
    else:
        print("  No path found.")

# ─────────────────────────────────────────────
# RUN ALL THREE
# ─────────────────────────────────────────────
hc_path,  hc_order,  hc_cost  = hill_climbing(graph, heuristics, START, GOAL)
bfs_path, bfs_order, bfs_cost = best_first_search(graph, heuristics, START, GOAL)
ast_path, ast_order, ast_cost = astar(graph, heuristics, START, GOAL)

print_results("HILL CLIMBING",       hc_path,  hc_order,  hc_cost)
print_results("BEST-FIRST SEARCH",   bfs_path, bfs_order, bfs_cost)
print_results("A* SEARCH",           ast_path, ast_order, ast_cost)

# ─────────────────────────────────────────────
# JUSTIFICATION
# ─────────────────────────────────────────────
print(f"\n{'='*50}")
print("  JUSTIFICATION — Shortest Path to L")
print(f"{'='*50}")
costs = {}
if hc_cost  is not None: costs["Hill Climbing"]     = (hc_path,  hc_cost)
if bfs_cost is not None: costs["Best-First Search"]  = (bfs_path, bfs_cost)
if ast_cost is not None: costs["A* Search"]          = (ast_path, ast_cost)

best_alg = min(costs, key=lambda k: costs[k][1])
best_p, best_c = costs[best_alg]
print(f"\n  Algorithm     : {best_alg}")
print(f"  Shortest path : {' → '.join(best_p)}")
print(f"  Total distance: {best_c} km")
print(f"\n  A* is guaranteed optimal because it uses f(n)=g(n)+h(n),")
print(f"  where h(n) is admissible (never overestimates true cost).")
print(f"  Best-First and Hill Climbing are greedy—faster but not")
print(f"  guaranteed to find the optimal path.\n")

# ─────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────
def path_to_edges(path):
    return [(path[i], path[i+1]) for i in range(len(path)-1)] if path else []

G = nx.DiGraph()
for node, neighbors in graph.items():
    for neighbor, weight in neighbors:
        G.add_edge(node, neighbor, weight=weight)

all_edges   = list(G.edges())
edge_labels = nx.get_edge_attributes(G, 'weight')
pos         = node_positions

fig, axes = plt.subplots(1, 3, figsize=(20, 7))
fig.patch.set_facecolor('#0f0f1a')

configs = [
    ("Hill Climbing",     hc_path,  hc_order,  hc_cost,  '#ff6b6b'),
    ("Best-First Search", bfs_path, bfs_order, bfs_cost, '#ffd93d'),
    ("A* Search",         ast_path, ast_order, ast_cost, '#6bcb77'),
]

for ax, (title, path, order, cost, colour) in zip(axes, configs):
    ax.set_facecolor('#0f0f1a')
    ax.set_title(f"{title}\nOrder: {' → '.join(order)}",
                 color='white', fontsize=8.5, pad=10,
                 fontfamily='monospace')

    path_edges = path_to_edges(path) if path else []

    # Draw all edges grey
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=all_edges,
                           edge_color='#444466', arrows=True,
                           arrowsize=15, width=1.2,
                           connectionstyle='arc3,rad=0.05')

    # Draw path edges coloured
    if path_edges:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=path_edges,
                               edge_color=colour, arrows=True,
                               arrowsize=20, width=3.5,
                               connectionstyle='arc3,rad=0.05')

    # Node colours
    node_cols = []
    for n in G.nodes():
        if n == 'A':          node_cols.append('#4dabf7')
        elif n == 'L':        node_cols.append('#f06595')
        elif path and n in path: node_cols.append(colour)
        else:                 node_cols.append('#2c2c4a')

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_cols,
                           node_size=600, linewidths=1.5,
                           edgecolors='white')

    # Labels with heuristic
    labels = {n: f"{n}\nh={heuristics[n]}" for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=6.5, font_color='white',
                            font_family='monospace')

    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 ax=ax, font_size=6,
                                 font_color='#aaaacc',
                                 bbox=dict(alpha=0))

    cost_str = f"Cost: {cost} km" if cost is not None else "Stuck / No path"
    ax.text(0.5, -0.04, cost_str, transform=ax.transAxes,
            ha='center', color=colour, fontsize=9,
            fontfamily='monospace',
            fontweight='bold')
    ax.axis('off')

# Legend
leg_items = [
    mpatches.Patch(color='#4dabf7', label='Start (A)'),
    mpatches.Patch(color='#f06595', label='Goal  (L)'),
    mpatches.Patch(color='#ff6b6b', label='Hill Climbing path'),
    mpatches.Patch(color='#ffd93d', label='Best-First path'),
    mpatches.Patch(color='#6bcb77', label='A* path'),
]
fig.legend(handles=leg_items, loc='lower center', ncol=5,
           facecolor='#1a1a2e', edgecolor='none',
           labelcolor='white', fontsize=8.5)

plt.suptitle("Graph Search Comparison — Hill Climbing | Best-First | A*",
             color='white', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('graph_search.png',
            dpi=150, bbox_inches='tight',
            facecolor='#0f0f1a')
plt.show()
print("\n✓ Visualisation saved to graph_search.png  (same folder as this script)")