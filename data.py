from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import scipy.io as sio
import torch
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset


TRENTO_CLASSES: Dict[int, Dict[str, object]] = {
    1: {"class_name": "Apple trees", "training": 129, "test": 3905, "samples": 4034},
    2: {"class_name": "Buildings", "training": 125, "test": 2778, "samples": 2903},
    3: {"class_name": "Ground", "training": 105, "test": 374, "samples": 479},
    4: {"class_name": "Wood", "training": 154, "test": 8969, "samples": 9123},
    5: {"class_name": "Vineyard", "training": 184, "test": 10317, "samples": 10501},
    6: {"class_name": "Roads", "training": 122, "test": 3052, "samples": 3174},
}


@dataclass
class PreparedData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    scaler: StandardScaler
    class_info: Dict[int, Dict[str, object]]
    train_shape: Tuple[int, ...]
    val_shape: Tuple[int, ...]
    test_shape: Tuple[int, ...]


class TrentoSceneDataset(Dataset):
    def __init__(
        self,
        hsi: np.ndarray,
        lidar: np.ndarray,
        gt: np.ndarray,
        patch_size: int,
        scaler: StandardScaler | None = None,
        pad: bool = True,
        predict_background: bool = False,
        pad_mode: str = "reflect",
    ):
        if patch_size % 2 != 1:
            raise ValueError("patch_size must be an odd integer")

        self.patch_size = patch_size
        self.scaler = scaler
        self.half = patch_size // 2
        self.gt_shape = gt.shape
        self.coords = np.argwhere(np.ones_like(gt, dtype=bool) if predict_background else gt > 0)

        if pad:
            self.hsi = np.pad(hsi, ((self.half, self.half), (self.half, self.half), (0, 0)), mode=pad_mode)
            self.lidar = np.pad(lidar, ((self.half, self.half), (self.half, self.half), (0, 0)), mode=pad_mode)
            self.offset = self.half
        else:
            self.hsi = hsi
            self.lidar = lidar
            self.offset = 0

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row, col = self.coords[index]
        src_row = row + self.offset
        src_col = col + self.offset
        row_start = src_row - self.half
        row_end = src_row + self.half + 1
        col_start = src_col - self.half
        col_end = src_col + self.half + 1

        hsi_patch = self.hsi[row_start:row_end, col_start:col_end, :]
        lidar_patch = self.lidar[row_start:row_end, col_start:col_end, :]
        patch = np.concatenate((hsi_patch, lidar_patch), axis=2).astype(np.float32)

        if self.scaler is not None:
            patch = self.scaler.transform(patch.reshape(1, -1)).reshape(self.patch_size, self.patch_size, -1)

        return torch.from_numpy(patch.astype(np.float32)), torch.tensor([row, col], dtype=torch.long)


def load_trento_data(data_dir: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data_dir = Path(data_dir)
    hsi = sio.loadmat(data_dir / "Trento_HSI.mat")["HSI_data"].astype(np.float32)
    lidar = sio.loadmat(data_dir / "Trento_LiDAR_data.mat")["LiDAR_data"].astype(np.float32)
    gt = sio.loadmat(data_dir / "Trento_GT.mat")["ground"].astype(np.int64)

    if lidar.ndim == 2:
        lidar = lidar[..., np.newaxis]
    return hsi, lidar, gt


def normalize_data(data: np.ndarray, method: str = "minmax") -> np.ndarray:
    if method == "none":
        return data.astype(np.float32)

    original_shape = data.shape
    flat_data = data.reshape(-1, original_shape[-1])

    if method == "minmax":
        min_values = flat_data.min(axis=0, keepdims=True)
        max_values = flat_data.max(axis=0, keepdims=True)
        denom = np.where(max_values > min_values, max_values - min_values, 1.0)
        normalized = (flat_data - min_values) / denom
    elif method == "zscore":
        mean = flat_data.mean(axis=0, keepdims=True)
        std = flat_data.std(axis=0, keepdims=True)
        normalized = (flat_data - mean) / np.where(std > 0, std, 1.0)
    else:
        raise ValueError("normalize_method must be one of: minmax, zscore, none")

    return normalized.reshape(original_shape).astype(np.float32)


def extract_patches(
    hsi: np.ndarray,
    lidar: np.ndarray,
    gt: np.ndarray,
    patch_size: int,
    class_info: Dict[int, Dict[str, object]] = TRENTO_CLASSES,
    pad: bool = True,
    pad_mode: str = "reflect",
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if patch_size % 2 != 1:
        raise ValueError("patch_size must be an odd integer")

    rng = rng or np.random.default_rng()
    half = patch_size // 2

    if pad:
        hsi_source = np.pad(hsi, ((half, half), (half, half), (0, 0)), mode=pad_mode)
        lidar_source = np.pad(lidar, ((half, half), (half, half), (0, 0)), mode=pad_mode)
        offset = half
    else:
        hsi_source = hsi
        lidar_source = lidar
        offset = 0

    hsi_samples = []
    lidar_samples = []
    labels = []

    for label in class_info:
        coords = np.argwhere(gt == label)
        rng.shuffle(coords)
        target_count = int(class_info[label]["samples"])
        collected = 0

        for row, col in coords:
            src_row = row + offset
            src_col = col + offset
            row_start = src_row - half
            row_end = src_row + half + 1
            col_start = src_col - half
            col_end = src_col + half + 1

            if row_start < 0 or col_start < 0:
                continue
            if row_end > hsi_source.shape[0] or col_end > hsi_source.shape[1]:
                continue

            hsi_samples.append(hsi_source[row_start:row_end, col_start:col_end, :])
            lidar_samples.append(lidar_source[row_start:row_end, col_start:col_end, :])
            labels.append(label)
            collected += 1

            if collected >= target_count:
                break

        if collected < target_count:
            raise ValueError(
                f"Class {label} has only {collected} valid patches, "
                f"but {target_count} were requested. Use pad=True or reduce patch_size."
            )

    return (
        np.asarray(hsi_samples, dtype=np.float32),
        np.asarray(lidar_samples, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
    )


def split_by_class(
    hsi_samples: np.ndarray,
    lidar_samples: np.ndarray,
    labels: np.ndarray,
    class_info: Dict[int, Dict[str, object]] = TRENTO_CLASSES,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng()
    train_indices: list[np.ndarray] = []
    test_indices: list[np.ndarray] = []

    for label, info in class_info.items():
        class_indices = np.where(labels == label)[0]
        rng.shuffle(class_indices)
        train_count = int(info["training"])
        train_indices.append(class_indices[:train_count])
        test_indices.append(class_indices[train_count:])

    train_idx = np.concatenate(train_indices)
    test_idx = np.concatenate(test_indices)

    return (
        hsi_samples[train_idx],
        lidar_samples[train_idx],
        labels[train_idx],
        hsi_samples[test_idx],
        lidar_samples[test_idx],
        labels[test_idx],
    )


def augment_training_data(
    data: np.ndarray,
    labels: np.ndarray,
    rotations: Iterable[int] = (45, 90, 135),
    flip_up_down: bool = True,
    flip_left_right: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    augmented_data = []
    augmented_labels = []

    for sample, label in zip(data, labels):
        augmented_data.append(sample)
        augmented_labels.append(label)

        for angle in rotations:
            augmented_data.append(rotate(sample, angle, axes=(0, 1), reshape=False, mode="nearest"))
            augmented_labels.append(label)

        if flip_up_down:
            augmented_data.append(np.flipud(sample))
            augmented_labels.append(label)

        if flip_left_right:
            augmented_data.append(np.fliplr(sample))
            augmented_labels.append(label)

    return np.asarray(augmented_data, dtype=np.float32), np.asarray(augmented_labels, dtype=np.int64)


def standardize_splits(
    x_train: np.ndarray,
    x_val: np.ndarray,
    x_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    train_shape = x_train.shape
    val_shape = x_val.shape
    test_shape = x_test.shape

    scaler = StandardScaler()
    x_train_flat = x_train.reshape(train_shape[0], -1)
    x_val_flat = x_val.reshape(val_shape[0], -1)
    x_test_flat = x_test.reshape(test_shape[0], -1)

    x_train = scaler.fit_transform(x_train_flat).reshape(train_shape)
    x_val = scaler.transform(x_val_flat).reshape(val_shape)
    x_test = scaler.transform(x_test_flat).reshape(test_shape)

    return x_train.astype(np.float32), x_val.astype(np.float32), x_test.astype(np.float32), scaler


def make_tensor_loader(
    data: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    zero_based_labels = labels.astype(np.int64) - 1
    dataset = TensorDataset(torch.from_numpy(data.astype(np.float32)), torch.from_numpy(zero_based_labels).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def prepare_trento_dataloaders(
    data_dir: str | Path = "Trento",
    patch_size: int = 11,
    batch_size: int = 32,
    val_size: float = 0.1,
    seed: int = 42,
    normalize_method: str = "minmax",
    augment: bool = True,
    pad_patches: bool = True,
    num_workers: int = 0,
) -> PreparedData:
    rng = np.random.default_rng(seed)
    hsi, lidar, gt = load_trento_data(data_dir)
    hsi = normalize_data(hsi, normalize_method)
    lidar = normalize_data(lidar, normalize_method)

    hsi_samples, lidar_samples, labels = extract_patches(
        hsi=hsi,
        lidar=lidar,
        gt=gt,
        patch_size=patch_size,
        class_info=TRENTO_CLASSES,
        pad=pad_patches,
        rng=rng,
    )
    hsi_train, lidar_train, y_train, hsi_test, lidar_test, y_test = split_by_class(
        hsi_samples, lidar_samples, labels, TRENTO_CLASSES, rng
    )

    x_train = np.concatenate((hsi_train, lidar_train), axis=3)
    x_test = np.concatenate((hsi_test, lidar_test), axis=3)

    if augment:
        x_train, y_train = augment_training_data(x_train, y_train)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=val_size,
        random_state=seed,
        stratify=y_train,
    )
    x_train, x_val, x_test, scaler = standardize_splits(x_train, x_val, x_test)

    return PreparedData(
        train_loader=make_tensor_loader(x_train, y_train, batch_size, True, num_workers),
        val_loader=make_tensor_loader(x_val, y_val, batch_size, False, num_workers),
        test_loader=make_tensor_loader(x_test, y_test, batch_size, False, num_workers),
        scaler=scaler,
        class_info=TRENTO_CLASSES,
        train_shape=x_train.shape,
        val_shape=x_val.shape,
        test_shape=x_test.shape,
    )


def prepare_trento_scene_loader(
    data_dir: str | Path,
    patch_size: int,
    scaler: StandardScaler,
    batch_size: int = 128,
    normalize_method: str = "minmax",
    pad_patches: bool = True,
    predict_background: bool = False,
    num_workers: int = 0,
) -> Tuple[DataLoader, np.ndarray]:
    hsi, lidar, gt = load_trento_data(data_dir)
    hsi = normalize_data(hsi, normalize_method)
    lidar = normalize_data(lidar, normalize_method)
    dataset = TrentoSceneDataset(
        hsi=hsi,
        lidar=lidar,
        gt=gt,
        patch_size=patch_size,
        scaler=scaler,
        pad=pad_patches,
        predict_background=predict_background,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return loader, gt
