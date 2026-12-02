import numpy as np


def normalized_state(obs):
    """The 34 input features shared by training and dashboard inference."""
    return np.concatenate([
        np.ravel(obs["local_view"]) / 6,
        np.ravel(obs["agent_pos"]) / 30,
        np.ravel(obs["score"]) / 1000,
        np.ravel(obs["lives"]) / 5,
        np.ravel(obs["treasures_left"]) / 20,
        np.ravel(obs["hint_direction"]),
    ]).astype(np.float32)
