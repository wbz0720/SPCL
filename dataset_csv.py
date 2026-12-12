from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from torch.utils.data import Dataset


DEFAULT_WAVEFORM_LEN = 72_000
DEFAULT_CIR_SHAPE = (480, 149)


def _mat_struct_real_imag_to_complex(value):
    if isinstance(value, np.ndarray) and value.dtype.fields is not None:
        fields = set(value.dtype.fields.keys())
        if {"real", "imag"}.issubset(fields):
            return value["real"] + 1j * value["imag"]
    return value


def _load_mat_v73_with_h5py(path: Path) -> dict:
    import h5py

    def read_object(obj):
        if isinstance(obj, h5py.Dataset):
            value = _mat_struct_real_imag_to_complex(obj[()])
            if isinstance(value, np.ndarray) and value.ndim >= 2:
                value = value.T
            return value

        if isinstance(obj, h5py.Group):
            keys = set(obj.keys())
            if {"real", "imag"}.issubset(keys):
                return read_object(obj["real"]) + 1j * read_object(obj["imag"])
            return {key: read_object(item) for key, item in obj.items()}

        return obj

    data = {}
    with h5py.File(path, "r") as file:
        for key in file.keys():
            if not key.startswith("#"):
                data[key] = read_object(file[key])
    return data


def _load_mat(path: Path) -> dict:
    try:
        data = sio.loadmat(str(path))
        return {
            key: _mat_struct_real_imag_to_complex(value)
            for key, value in data.items()
        }
    except NotImplementedError as error:
        message = str(error).lower()
        if "matlab v7.3" in message or "hdf" in message:
            return _load_mat_v73_with_h5py(path)
        raise


def _to_float32_array(value) -> np.ndarray:
    if isinstance(value, dict) and {"real", "imag"}.issubset(value.keys()):
        value = np.asarray(value["real"]) + 1j * np.asarray(value["imag"])

    value = _mat_struct_real_imag_to_complex(value)
    value = np.asarray(value)
    value = np.squeeze(value)

    if value.dtype.fields is not None:
        value = _mat_struct_real_imag_to_complex(value)

    if np.iscomplexobj(value):
        value = np.abs(value)

    return value.astype(np.float32)


class WaveCIRCSVDataset(Dataset):
    """Load paired waveform and CIR samples from MATLAB files."""

    def __init__(
        self,
        csv_path: str,
        waveform_len: int = DEFAULT_WAVEFORM_LEN,
        cir_shape: Tuple[int, int] = DEFAULT_CIR_SHAPE,
        normalize_waveform: bool = True,
        normalize_cir: bool = True,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)

        missing = {"path", "label"} - set(self.df.columns)
        if missing:
            raise ValueError(
                f"CSV {self.csv_path} is missing columns: {sorted(missing)}"
            )

        self.waveform_len = waveform_len
        self.cir_shape = cir_shape
        self.normalize_waveform = normalize_waveform
        self.normalize_cir = normalize_cir

        self.paths = [Path(path) for path in self.df["path"].tolist()]
        self.labels = [int(label) for label in self.df["label"].tolist()]

        if not self.paths:
            raise RuntimeError(f"No samples found in {self.csv_path}")

    def __len__(self) -> int:
        return len(self.paths)

    def _fix_waveform(self, waveform) -> np.ndarray:
        waveform = _to_float32_array(waveform)
        if waveform.ndim != 1:
            waveform = waveform.reshape(-1)

        length = waveform.shape[0]
        if length > self.waveform_len:
            start = (length - self.waveform_len) // 2
            waveform = waveform[start : start + self.waveform_len]
        elif length < self.waveform_len:
            waveform = np.pad(
                waveform,
                (0, self.waveform_len - length),
                mode="constant",
            )

        if self.normalize_waveform:
            waveform = waveform - waveform.mean()
            waveform = waveform / (waveform.std() + 1e-6)

        return waveform.astype(np.float32)

    def _fix_cir(self, cir) -> np.ndarray:
        cir = _to_float32_array(cir)
        if cir.ndim != 2:
            cir = np.squeeze(cir)
            if cir.ndim != 2:
                raise ValueError(
                    f"Expected CIR to be 2D after squeeze, got {cir.shape}"
                )

        target_d, target_t = self.cir_shape
        distance_bins, time_bins = cir.shape

        if (distance_bins, time_bins) == (target_t, target_d):
            cir = cir.T
            distance_bins, time_bins = cir.shape

        if distance_bins > target_d:
            start = (distance_bins - target_d) // 2
            cir = cir[start : start + target_d, :]
        elif distance_bins < target_d:
            cir = np.pad(
                cir,
                ((0, target_d - distance_bins), (0, 0)),
                mode="constant",
            )

        distance_bins, time_bins = cir.shape
        if time_bins > target_t:
            start = (time_bins - target_t) // 2
            cir = cir[:, start : start + target_t]
        elif time_bins < target_t:
            cir = np.pad(
                cir,
                ((0, 0), (0, target_t - time_bins)),
                mode="constant",
            )

        if self.normalize_cir:
            cir = cir - cir.mean()
            cir = cir / (cir.std() + 1e-6)

        return cir.astype(np.float32)

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index]
        data = _load_mat(path)

        if "waveform" not in data or "cir" not in data:
            raise KeyError(
                f"{path} must contain 'waveform' and 'cir'. "
                f"Found keys: {list(data.keys())}"
            )

        waveform = self._fix_waveform(data["waveform"])
        cir = self._fix_cir(data["cir"])

        return {
            "waveform": torch.from_numpy(waveform).unsqueeze(0),
            "cir": torch.from_numpy(cir).unsqueeze(0),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
            "path": str(path),
        }
