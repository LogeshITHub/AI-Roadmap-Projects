"""Project 10 (Part 1) - Q-Learning on a GridWorld
===============================================
Covers: agent, environment, state, action, reward, policy,
Q-table, Bellman update (Q-learning), epsilon-greedy exploration,
epsilon decay, alpha (learning rate), gamma (discount factor),
episodes, terminal states, greedy path extraction.

Grid legend:
  S = start (0,0)     G = goal (+1, episode ends)
  T = trap (-1, ends) # = wall (cannot enter)
  . = normal cell (step cost -0.02)

Run: python q_learning_gridworld.py
"""

import random

GRID = [
    "S...T",
    ".#.#.",
    ".#...",
    "...#.",
    "....G",
]
ROWS, COLS = len(GRID), len(GRID[0])

# 4 actions: up, down, left, right
ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
ACTION_NAMES = ["U", "D", "L", "R"]
ARROWS = {0: "^", 1: "v", 2: "<", 3: ">"}


def is_terminal(state):
    r, c = state
    return GRID[r][c] in ("G", "T")


def step(state, action):
    """Environment transition: returns (next_state, reward, done)."""
    r, c = state
    dr, dc = ACTIONS[action]
    nr, nc = r + dr, c + dc

    # wall or outside grid: stay in place with a small penalty
    if not (0 <= nr < ROWS and 0 <= nc < COLS) or GRID[nr][nc] == "#":
        return state, -0.05, False

    ch = GRID[nr][nc]
    if ch == "G":
        return (nr, nc), 1.0, True
    if ch == "T":
        return (nr, nc), -1.0, True
    return (nr, nc), -0.02, False


def train(episodes=1200, alpha=0.1, gamma=0.95, eps_start=1.0, eps_end=0.05, seed=0):
    """Q-learning with epsilon-greedy exploration."""
    random.seed(seed)
    # Q-table: one list of 4 action values per non-wall state
    Q = {(r, c): [0.0] * 4 for r in range(ROWS) for c in range(COLS) if GRID[r][c] != "#"}
    episodes_reward = []

    for ep in range(episodes):
        # epsilon decays linearly over training: explore early, exploit later
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / episodes)
        state = (0, 0)
        total_reward = 0.0

        for _ in range(200):                       # max steps per episode
            if random.random() < eps:
                action = random.randrange(4)       # explore: random action
            else:
                action = max(range(4), key=lambda a: Q[state][a])  # exploit: best known

            next_state, reward, done = step(state, action)

            # Q-learning target: r + gamma * max_a' Q(s', a')   (0 if terminal)
            best_next = 0.0 if done else max(Q[next_state])
            td_target = reward + gamma * best_next
            # Bellman update (temporal difference learning)
            Q[state][action] += alpha * (td_target - Q[state][action])

            total_reward += reward
            state = next_state
            if done:
                break

        episodes_reward.append(total_reward)

    return Q, episodes_reward


def print_policy(Q):
    print("\nLearned policy (arrow = best action in each state):")
    for r in range(ROWS):
        cells = []
        for c in range(COLS):
            ch = GRID[r][c]
            if ch in "#GT":
                cells.append(ch)
            else:
                best_action = max(range(4), key=lambda a: Q[(r, c)][a])
                cells.append(ARROWS[best_action])
        print("  " + " ".join(cells))


def greedy_path(Q, start=(0, 0), max_steps=30):
    """Follow the greedy policy (argmax Q) from start and record the path."""
    state = start
    path = [state]
    visited = {state}
    for _ in range(max_steps):
        if is_terminal(state):
            break
        action = max(range(4), key=lambda a: Q[state][a])
        next_state, _, _ = step(state, action)
        path.append(next_state)
        if next_state in visited:        # loop detected -> stop
            break
        visited.add(next_state)
        state = next_state
    return path


def main():
    episodes = 1200
    print("=" * 62)
    print("Q-LEARNING ON GRIDWORLD")
    print("=" * 62)
    print(f"grid {ROWS}x{COLS} | episodes={episodes} | alpha=0.1 | gamma=0.95")
    print("legend: S=start G=goal(+1) T=trap(-1) #=wall .=step(-0.02)")

    Q, rewards = train(episodes=episodes)

    first_100 = sum(rewards[:100]) / 100
    last_100 = sum(rewards[-100:]) / 100
    print("\nLearning curve (average reward per episode):")
    for start in range(0, episodes, 200):
        block = rewards[start:start + 200]
        print(f"  episodes {start + 1:4d}-{start + len(block):4d}: avg reward = {sum(block) / len(block):+.3f}")
    print(f"\nfirst 100 episodes avg = {first_100:+.3f}  ->  last 100 episodes avg = {last_100:+.3f}")
    print("(random walking gets negative rewards; after learning the agent reaches the goal)")

    print_policy(Q)

    path = greedy_path(Q)
    end = path[-1]
    end_char = GRID[end[0]][end[1]]
    readable = " -> ".join(f"({r},{c})" for r, c in path)
    print(f"\nGreedy path from start ({len(path) - 1} steps):")
    print("  " + readable)
    print(f"  ends at {end} = '{end_char}'")

    # Show a few Q-values of the start state
    print("\nQ-values at start state (0,0):")
    for a, name in enumerate(ACTION_NAMES):
        print(f"  action {name}: Q = {Q[(0, 0)][a]:+.4f}")
    print("\nDone. Next: run rlhf_reward_model.py.")


if __name__ == "__main__":
    main()
