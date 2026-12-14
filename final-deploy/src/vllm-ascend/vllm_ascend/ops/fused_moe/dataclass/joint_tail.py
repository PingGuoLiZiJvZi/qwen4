# SPDX-License-Identifier: Apache-2.0
"""Ephemeral local joint-MLP tail inputs, valid only inside one MoE forward."""
from dataclasses import dataclass
from typing import Any
import torch

@dataclass(frozen=True)
class JointMoETailPayload:
    source: torch.Tensor
    projected: torch.Tensor
    probabilities: torch.Tensor
    engine: Any  # Static DLL handle only; it owns no current-call tensors.
