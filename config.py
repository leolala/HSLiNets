from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    data_dir: Path = Path("Trento")
    patch_size: int = 11
    batch_size: int = 32
    epochs: int = 100
    patience: int = 30
    learning_rate: float = 1e-6
    seed: int = 42
    val_size: float = 0.1
    num_workers: int = 0
    hidden_dim: int = 512
    output_dim: int = 256
    delta_param_init: float = 0.01
    num_classes: int = 6
    hsi_bands: int = 63
    lidar_bands: int = 1
    normalize_method: str = "minmax"
    augment: bool = True
    pad_patches: bool = True
    checkpoint_dir: Path = Path("checkpoints")

    @property
    def in_channels(self) -> int:
        return self.hsi_bands + self.lidar_bands

    @property
    def checkpoint_path(self) -> Path:
        name = f"Early_fusionp{self.patch_size}_trento_model_state_dict.pth"
        return self.checkpoint_dir / name
