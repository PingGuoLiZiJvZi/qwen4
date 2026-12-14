"""Public in-place Qwen4 TP2 decode round."""
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Round:
    ids: Any
    lengths: Any
    winners: Any
    emitted: Any
    accepted: Any
    state: Any
    trace: Any = None


def allocate_round(batch, device, state):
    """Allocate five separately aligned views in a single D2D transfer span."""
    import torch
    if batch not in (1, 2):
        raise ValueError("expected B1 or B2")
    x = torch.zeros((5, 8), dtype=torch.int32, device=device)
    rows = [x[j, :4*batch].view(batch, 4) for j in range(3)]
    return Round(rows[0], x[4, :batch], rows[1], rows[2], x[3, :batch], state)
