import copy
import random
import matplotlib.pyplot as plt
import numpy as np

rows, cols = (4,4)
grid = [[0] * cols for _ in range(rows)]

# 1 = win terminal
# -1 = lose terminal
# 0 = non-terminal
# 2 = obstacle

grid[1][1] = 2
grid[0][3] = 1
grid[1][3] = -1

def get_actions(state):
    #Return possible actions from given state
    actions = []
    srow, scol = state

    if srow + 1 < rows and grid[srow + 1][scol] != 2:
        actions.append('down')
    if srow - 1 >= 0 and grid[srow - 1][scol] != 2:
        actions.append('up')
    if scol + 1 < cols and grid[srow][scol + 1] != 2:
        actions.append('right')
    if scol - 1 >= 0 and grid[srow][scol - 1] != 2:
        actions.append('left')

    return actions

def get_transitions(state, action):
    srow, scol = state

    #default = dont move
    nrow, ncol = srow, scol

    #move
    if action == 'up':
        if srow - 1 >= 0 and grid[srow - 1][scol] != 2:
            nrow -= 1
    elif action == 'down':
        if srow + 1 < rows and grid[srow + 1][scol] != 2:
            nrow += 1
    elif action == 'left':
        if scol - 1 >= 0 and grid[srow][scol - 1] != 2:
            ncol -= 1
    elif action == 'right':
        if scol + 1 < cols and grid[srow][scol + 1] != 2:
            ncol += 1
    
    next_state = (nrow, ncol)
    reward = grid[nrow][ncol]
    return[(1.0, next_state, reward)] #Deterministic transition for now
    

V = {}
for row in range(rows):
    for col in range(cols):
        if grid[row][col] != 2:
            V[(row, col)] = 0.0

def value_iteration(V, gamma=0.9, theta=1e-4):
    while True:
        delta = 0
        V_new = copy.deepcopy(V)

        for state in V:
            row, col = state
            #skip terminals
            if grid[row][col] in [1, -1]: 
                continue

            action_values = []
            for action in get_actions(state):
                total = 0
                for prob, next_state, reward in get_transitions(state, action):
                    total += prob * (reward + gamma * V[next_state])
                action_values.append(total)

            best_value = max(action_values)
            delta = max(delta, abs(V_new[state] - best_value))
            V_new[state] = best_value

        V = V_new
        if delta < theta:
            break

    return V

arrow_map = {
    'up': '↑',
    'down': '↓',
    'left': '←',
    'right': '→',
    None: '.'
}

def print_policy(policy):
    for r in range(rows):
        row_str = ''
        for c in range(cols):
            cell = grid[r][c]
            if cell == 2:
                row_str += ' X '
            elif cell == 1:
                row_str += ' T '
            elif cell == -1:
                row_str += ' T '
            else:
                action = policy.get((r, c), None)
                row_str += f' {arrow_map[action]} '
        print(row_str)


def get_policy(V):
    policy = {}
    for state in V:
        row, col = state
        if grid[row][col] in [1, -1]:
            policy[state] = None #no action at terminal
            continue

        action_values = {}
        for action in get_actions(state):
            total = 0
            for prob, next_state, reward in get_transitions(state, action):
                total += prob * (reward + V[next_state])
            action_values[action] = total

        best_action = max(action_values, key=action_values.get)
        policy[state] = best_action
    
    return policy


def simulate(policy, start):
    state = start
    path = [state]

    while grid[state[0]][state[1]] not in [1, -1]:
        action = policy[state]
        print(f"Current state: {state}, Action: {action}")

        transitions = get_transitions(state, action)
        _, next_state, _ = transitions[0]  # Assuming deterministic transitions

        path.append(next_state)
        state = next_state

    print(f"Final state: {state}, Reward: {grid[state[0]][state[1]]}")
    print(f"Path taken: {path}")
    print_policy(policy)

simulate(get_policy(value_iteration(V)), (2, 0))


