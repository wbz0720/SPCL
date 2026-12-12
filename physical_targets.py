from __future__ import annotations

import torch
import torch.nn.functional as F


def delta_energy_envelope(
    waveform: torch.Tensor,
    num_windows: int = 128,
) -> torch.Tensor:
    """Compute first-order differences of short-time waveform energy."""
    if waveform.ndim != 3:
        raise ValueError(
            f"Expected waveform with shape [B, C, T], got {waveform.shape}"
        )

    energy = F.adaptive_avg_pool1d(
        waveform.square(),
        num_windows + 1,
    )
    energy = energy.mean(dim=1)
    return energy[:, 1:] - energy[:, :-1]


def delta_distance_profile(cir: torch.Tensor) -> torch.Tensor:
    """Compute first-order energy differences across CIR distance bins."""
    if cir.ndim != 4:
        raise ValueError(
            f"Expected CIR with shape [B, C, D, T], got {cir.shape}"
        )

    profile = cir.square().mean(dim=-1).mean(dim=1)
    return profile[:, 1:] - profile[:, :-1]
