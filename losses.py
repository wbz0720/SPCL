from __future__ import annotations

import torch
import torch.nn.functional as F


def directional_info_nce(
    anchor: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 0.07,
) -> tuple[torch.Tensor, torch.Tensor]:
    """InfoNCE from one physical view to the other."""
    anchor = F.normalize(anchor, dim=-1)
    target = F.normalize(target, dim=-1)

    logits = anchor @ target.T
    logits = logits / temperature

    labels = torch.arange(anchor.size(0), device=anchor.device)
    loss = F.cross_entropy(logits, labels)
    accuracy = (logits.argmax(dim=1) == labels).float().mean()
    return loss, accuracy


def cross_view_contrastive_loss(
    z_wave: torch.Tensor,
    z_cir: torch.Tensor,
    temperature: float = 0.07,
    use_wave_to_cir: bool = True,
    use_cir_to_wave: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute one-way or bidirectional cross-view contrastive loss."""
    zero = z_wave.new_zeros(())

    loss_wave_to_cir = zero
    acc_wave_to_cir = zero
    if use_wave_to_cir:
        loss_wave_to_cir, acc_wave_to_cir = directional_info_nce(
            z_wave,
            z_cir,
            temperature,
        )

    loss_cir_to_wave = zero
    acc_cir_to_wave = zero
    if use_cir_to_wave:
        loss_cir_to_wave, acc_cir_to_wave = directional_info_nce(
            z_cir,
            z_wave,
            temperature,
        )

    active_losses = []
    active_accuracies = []

    if use_wave_to_cir:
        active_losses.append(loss_wave_to_cir)
        active_accuracies.append(acc_wave_to_cir)

    if use_cir_to_wave:
        active_losses.append(loss_cir_to_wave)
        active_accuracies.append(acc_cir_to_wave)

    if active_losses:
        loss = torch.stack(active_losses).mean()
        retrieval_accuracy = torch.stack(active_accuracies).mean()
    else:
        loss = zero
        retrieval_accuracy = zero

    return {
        "loss": loss,
        "loss_wave_to_cir": loss_wave_to_cir,
        "loss_cir_to_wave": loss_cir_to_wave,
        "retrieval_accuracy": retrieval_accuracy,
        "accuracy_wave_to_cir": acc_wave_to_cir,
        "accuracy_cir_to_wave": acc_cir_to_wave,
    }
