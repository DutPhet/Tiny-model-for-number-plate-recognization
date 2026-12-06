"""LPRNet model definition and checkpoint utilities for M3 training/export."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


LOGGER = logging.getLogger(__name__)


class small_basic_block(nn.Module):
    """The factorized convolution block used by sirius-ai/LPRNet_Pytorch."""

    def __init__(self, ch_in: int, ch_out: int) -> None:
        super().__init__()
        quarter = ch_out // 4
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, quarter, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(quarter, quarter, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.Conv2d(quarter, quarter, kernel_size=(1, 3), padding=(0, 1)),
            nn.ReLU(),
            nn.Conv2d(quarter, ch_out, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class MaxPool3dOnnxSafe(nn.Module):
    """Apply the upstream 3D pool to 4D feature maps through an explicit axis."""

    def __init__(self, kernel_size: Any, stride: Any) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        return F.max_pool3d(x.unsqueeze(1), self.kernel_size, self.stride).squeeze(1)


class LPRNet(nn.Module):
    """LPRNet with the pretrained sirius-ai backbone and a configurable CTC head."""

    keep_features = (2, 6, 13, 22)

    def __init__(
        self,
        num_classes: int = 32,
        dropout_rate: float = 0.5,
        lpr_max_len: int = 8,
        phase: bool | str = False,
        *,
        class_num: int | None = None,
    ) -> None:
        super().__init__()
        if class_num is not None:
            num_classes = int(class_num)
        if int(num_classes) < 2:
            raise ValueError("num_classes phải >= 2 (bao gồm CTC blank)")
        if not 0.0 <= float(dropout_rate) < 1.0:
            raise ValueError("dropout_rate phải thuộc [0, 1)")
        self.phase = phase
        self.lpr_max_len = int(lpr_max_len)
        self.class_num = int(num_classes)
        self.num_classes = int(num_classes)
        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1),  # 0
            nn.BatchNorm2d(num_features=64),                                     # 1
            nn.ReLU(),                                                            # 2
            MaxPool3dOnnxSafe(kernel_size=(1, 3, 3), stride=(1, 1, 1)),           # 3
            small_basic_block(ch_in=64, ch_out=128),                             # 4
            nn.BatchNorm2d(num_features=128),                                    # 5
            nn.ReLU(),                                                            # 6
            MaxPool3dOnnxSafe(kernel_size=(1, 3, 3), stride=(2, 1, 2)),           # 7
            small_basic_block(ch_in=64, ch_out=256),                             # 8
            nn.BatchNorm2d(num_features=256),                                    # 9
            nn.ReLU(),                                                            # 10
            small_basic_block(ch_in=256, ch_out=256),                            # 11
            nn.BatchNorm2d(num_features=256),                                    # 12
            nn.ReLU(),                                                            # 13
            MaxPool3dOnnxSafe(kernel_size=(1, 3, 3), stride=(4, 1, 2)),           # 14
            nn.Dropout(float(dropout_rate)),                                     # 15
            nn.Conv2d(in_channels=64, out_channels=256, kernel_size=(1, 4)),     # 16
            nn.BatchNorm2d(num_features=256),                                    # 17
            nn.ReLU(),                                                            # 18
            nn.Dropout(float(dropout_rate)),                                     # 19
            nn.Conv2d(256, self.num_classes, kernel_size=(13, 1), stride=1),     # 20
            nn.BatchNorm2d(num_features=self.num_classes),                       # 21
            nn.ReLU(),                                                            # 22
        )
        self.container = nn.Sequential(
            nn.Conv2d(
                in_channels=448 + self.num_classes,
                out_channels=self.num_classes,
                kernel_size=(1, 1),
                stride=(1, 1),
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 24, 94):
            raise ValueError(f"LPRNet input phải có shape (B, 3, 24, 94), nhận {tuple(x.shape)}")
        keep: list[Tensor] = []
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index in self.keep_features:
                keep.append(x)

        context: list[Tensor] = []
        for index, feature in enumerate(keep):
            if index in (0, 1):
                feature = F.avg_pool2d(feature, kernel_size=5, stride=5)
            elif index == 2:
                feature = F.avg_pool2d(feature, kernel_size=(4, 10), stride=(4, 2))
            mean_square = torch.mean(
                torch.pow(feature, 2), dim=(1, 2, 3), keepdim=True
            ).clamp(min=1e-6)
            context.append(torch.div(feature, mean_square))

        x = self.container(torch.cat(context, dim=1))
        return torch.mean(x, dim=2)


class LPRNetOnnxExportWrapper(nn.Module):
    """Return CTC probabilities in deployment layout ``(B, T, V)``."""

    def __init__(self, model: LPRNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: Tensor) -> Tensor:
        logits = self.model(x).transpose(1, 2)
        return torch.softmax(logits, dim=-1)


def _checkpoint_state(checkpoint: Any) -> dict[str, Tensor]:
    if isinstance(checkpoint, dict):
        for wrapper_key in ("model_state_dict", "state_dict"):
            wrapped = checkpoint.get(wrapper_key)
            if isinstance(wrapped, dict):
                checkpoint = wrapped
                break
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint phải là state_dict hoặc chứa model_state_dict/state_dict")
    state: dict[str, Tensor] = {}
    for raw_key, value in checkpoint.items():
        if not isinstance(raw_key, str) or not isinstance(value, Tensor):
            continue
        key = raw_key
        while key.startswith("module."):
            key = key[len("module.") :]
        state[key] = value
    if not state:
        raise ValueError("Không tìm thấy tensor state_dict trong checkpoint")
    return state


def load_pretrained_lprnet(
    model: LPRNet,
    checkpoint_path: str | Path,
) -> tuple[list[str], list[str]]:
    """Load all shape-compatible tensors, skipping classifier size mismatches."""
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint LPRNet: {path}")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch versions before weights_only was introduced.
        checkpoint = torch.load(path, map_location="cpu")
    source = _checkpoint_state(checkpoint)
    target = model.state_dict()
    loaded: dict[str, Tensor] = {}
    skipped: list[str] = []
    for key, value in source.items():
        if key not in target or tuple(value.shape) != tuple(target[key].shape):
            skipped.append(key)
        else:
            loaded[key] = value
    if not loaded:
        raise ValueError(f"Checkpoint không có tensor nào khớp shape với LPRNet: {path}")
    model.load_state_dict(loaded, strict=False)
    loaded_keys = sorted(loaded)
    skipped_keys = sorted(skipped)
    if skipped_keys:
        LOGGER.warning(
            "Nạp pretrained LPRNet: %d tensor; bỏ qua %d tensor lệch/không nhận diện: %s",
            len(loaded_keys),
            len(skipped_keys),
            ", ".join(skipped_keys),
        )
    else:
        LOGGER.info("Nạp pretrained LPRNet: %d tensor", len(loaded_keys))
    return loaded_keys, skipped_keys


__all__ = [
    "LPRNet",
    "LPRNetOnnxExportWrapper",
    "MaxPool3dOnnxSafe",
    "load_pretrained_lprnet",
    "small_basic_block",
]
