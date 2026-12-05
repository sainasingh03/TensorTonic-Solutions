def sarsa_update(q_table, state, action, reward, next_state, next_action, alpha, gamma):
    """
    Returns a copied Q-table after one SARSA update.
    """
    Q = [list(row) for row in q_table]
    Q[state][action] += alpha * (reward + gamma * Q[next_state][next_action] - Q[state][action])
    Q = [[round(float(v), 4) for v in row] for row in Q]
    return Q