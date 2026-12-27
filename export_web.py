"""Export the adaptive network in PyTorch memory order for the browser demo."""
from pathlib import Path
import json
import torch

if __name__ == "__main__":
    state = torch.load("weights/adaptive.pt", map_location="cpu", weights_only=True)
    weights = {k: [round(x, 8) for x in v.flatten().tolist()] for k, v in state.items() if k != "grid"}
    Path("docs/adaptive.json").write_text(json.dumps(weights, separators=(",", ":")))
