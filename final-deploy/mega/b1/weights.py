"""B1's position table. Both batch sizes bind the same b2.weights matrices."""
import torch


def rope(width, capacity, device):
    # Text positions have the same frequencies for all three MRoPE axes.
    freq = 1.0 / (1.e7 ** (torch.arange(0, width, 2).float() / width))
    angle = torch.outer(torch.arange(capacity, dtype=torch.float32), freq)
    return torch.cat((angle.cos(), angle.sin()), dim=1).to(device=device, dtype=torch.bfloat16)
