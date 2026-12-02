"""Run locally in the training environment, not on Vercel."""
import argparse

import numpy as np
import torch

from dashboard.game import model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("level", choices=["easy", "medium", "hard"])
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["policy_net"]
    weights = {}
    input_width = 34
    layers = sorted(int(k.split(".")[1]) for k in state if k.endswith(".weight"))
    for i, layer in enumerate(layers):
        w = state[f"network.{layer}.weight"].numpy()
        b = state[f"network.{layer}.bias"].numpy()
        if w.shape != (len(b), input_width):
            parser.error("Checkpoint does not match the dashboard observation format")
        weights[f"w{i}"], weights[f"b{i}"] = w, b
        input_width = len(b)
    if input_width != 4:
        parser.error("Expected four output actions")
    np.savez_compressed(model_path(args.level), **weights)
