from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvBlock2D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 2,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class WaveformEncoder(nn.Module):
    """Network architecture of waveform encoder: Five 1D CNN blocks followed by temporal Transformer blocks."""

    def __init__(
        self,
        output_dim: int = 256,
        transformer_depth: int = 2,
        transformer_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.cnn = nn.Sequential(
            ConvBlock1D(1, 32, kernel_size=15, stride=4),
            ConvBlock1D(32, 64, kernel_size=9, stride=4),
            ConvBlock1D(64, 128, kernel_size=7, stride=3),
            ConvBlock1D(128, 192, kernel_size=5, stride=3),
            ConvBlock1D(192, output_dim, kernel_size=5, stride=2),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=transformer_heads,
            dim_feedforward=output_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=transformer_depth,
        )
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.cnn(waveform)
        tokens = features.transpose(1, 2)
        tokens = self.transformer(tokens)
        tokens = self.norm(tokens)
        return tokens.mean(dim=1)


class CIREncoder(nn.Module):
    """Network architecture of CIR encoder: five-layer 2D CNN for the complete CIR map."""

    def __init__(self, output_dim: int = 256) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock2D(1, 32),
            ConvBlock2D(32, 64),
            ConvBlock2D(64, 128),
            ConvBlock2D(128, 192),
            ConvBlock2D(192, output_dim),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, cir: torch.Tensor) -> torch.Tensor:
        features = self.cnn(cir)
        return self.pool(features).flatten(1)


class ProjectionHead(nn.Module):
    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 512,
        output_dim: int = 256,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class PhysicalTargetDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding)


class SPCL(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 256,
        waveform_target_dim: int = 128,
        cir_distance_bins: int = 480,
    ) -> None:
        super().__init__()

        if cir_distance_bins < 2:
            raise ValueError("cir_distance_bins must be at least 2")

        self.embedding_dim = embedding_dim
        self.waveform_target_dim = waveform_target_dim
        self.cir_target_dim = cir_distance_bins - 1

        self.waveform_encoder = WaveformEncoder(output_dim=256)
        self.cir_encoder = CIREncoder(output_dim=256)

        self.waveform_projector = ProjectionHead(
            input_dim=256,
            output_dim=embedding_dim,
        )
        self.cir_projector = ProjectionHead(
            input_dim=256,
            output_dim=embedding_dim,
        )

        self.waveform_decoder = PhysicalTargetDecoder(
            input_dim=embedding_dim,
            output_dim=waveform_target_dim,
        )
        self.cir_decoder = PhysicalTargetDecoder(
            input_dim=embedding_dim,
            output_dim=self.cir_target_dim,
            hidden_dim=512,
        )

    def encode(
        self,
        waveform: torch.Tensor,
        cir: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_wave = self.waveform_encoder(waveform)
        h_cir = self.cir_encoder(cir)

        z_wave = self.waveform_projector(h_wave)
        z_cir = self.cir_projector(h_cir)

        return {
            "h_wave": h_wave,
            "h_cir": h_cir,
            "z_wave": z_wave,
            "z_cir": z_cir,
        }

    def forward(
        self,
        waveform: torch.Tensor,
        cir: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encode(waveform, cir)
        outputs["waveform_target_pred"] = self.waveform_decoder(
            outputs["z_wave"]
        )
        outputs["cir_target_pred"] = self.cir_decoder(outputs["z_cir"])
        return outputs


class DownstreamClassifier(nn.Module):
    """Downstream classifier: Frozen SPCL features followed by a small MLP classifier."""

    def __init__(
        self,
        backbone: SPCL,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone = backbone

        input_dim = backbone.embedding_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def extract_features(
        self,
        waveform: torch.Tensor,
        cir: torch.Tensor,
    ) -> torch.Tensor:
        self.backbone.eval()
        with torch.no_grad():
            outputs = self.backbone.encode(waveform, cir)

        return torch.cat(
            [outputs["z_wave"], outputs["z_cir"]],
            dim=-1,
        )

    def forward(
        self,
        waveform: torch.Tensor,
        cir: torch.Tensor,
    ) -> torch.Tensor:
        features = self.extract_features(waveform, cir)
        return self.classifier(features)
