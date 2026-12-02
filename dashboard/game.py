"""Web round snapshots and demo policies for the shared Gym environment."""
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

from env.treasure_env import (
    DYNAMIC_TRAP, FINAL_TREASURE, STATIC_TRAP, TREASURE, WALL, TreasureHuntEnv,
)

ROOT = Path(__file__).resolve().parents[1]
MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
STATE_FIELDS = (
    "map", "agent_pos", "lifelines", "score", "steps", "active_traps",
    "wall_hit_count", "last_min_distance", "final_treasure_pos", "final_treasure_unlocked",
)


def snapshot(env):
    return {**{key: getattr(env, key) for key in STATE_FIELDS},
            "visited_cells": list(env.visited_cells)}


def restore(level, saved):
    env = TreasureHuntEnv(level, headless=True)
    for key in STATE_FIELDS:
        setattr(env, key, saved[key])
    env.agent_pos = tuple(env.agent_pos)
    env.visited_cells = set(map(tuple, saved["visited_cells"]))
    return env


def frame(env, action=None, reward=0, total=0, reason=""):
    return dict(step=env.steps, board=env.map, position=env.agent_pos,
                score=env.score, lives=env.lifelines, hint=env.get_hint(),
                remaining=sum(row.count(TREASURE) for row in env.map),
                action=action, reward=round(reward, 3), total=round(total, 3), reason=reason)


def guide(env):
    """First move on a shortest safe route; cross traps only if necessary."""
    for avoid in ({WALL, STATIC_TRAP, DYNAMIC_TRAP}, {WALL}):
        queue = deque([(env.agent_pos, None)])
        seen = {env.agent_pos}
        while queue:
            (r, c), first = queue.popleft()
            for action, (dr, dc) in enumerate(MOVES):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < env.rows and 0 <= nc < env.cols):
                    continue
                tile = env.map[nr][nc]
                if tile in avoid or (nr, nc) in seen:
                    continue
                move = action if first is None else first
                if tile in (TREASURE, FINAL_TREASURE):
                    return move
                seen.add((nr, nc))
                queue.append(((nr, nc), move))
    return env.get_best_cornered_action()


def model_path(level):
    return ROOT / "analysis" / "models" / f"dqn_{level}.npz"


@lru_cache(maxsize=3)
def model_layers(level):
    with np.load(model_path(level), allow_pickle=False) as data:
        return [(data[f"w{i}"], data[f"b{i}"]) for i in range(len(data.files) // 2)]


def trained_action(env):
    from env.features import normalized_state

    values = normalized_state(env.get_observation())
    layers = model_layers(env.level)
    for i, (weight, bias) in enumerate(layers):
        values = weight @ values + bias
        if i < len(layers) - 1:
            values = np.maximum(values, 0)
    return int(values.argmax())
