from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from config import TrainConfig
from data import prepare_trento_dataloaders, prepare_trento_scene_loader
from model import build_early_fusion_model
from util import compute_metrics, get_device, load_model_state, print_metrics, set_seed
from visualization import plot_confusion_matrix, save_label_map


def evaluate_model(model: torch.nn.Module, test_loader, device: torch.device) -> tuple[dict[str, object], float]:
    model.eval()
    predictions = []
    actual_labels = []
    start_time = time.time()

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            predictions.extend(predicted.cpu().numpy())
            actual_labels.extend(labels.cpu().numpy())

    elapsed = time.time() - start_time
    return compute_metrics(actual_labels, predictions), elapsed


def predict_scene_map(
    model: torch.nn.Module,
    scene_loader,
    gt_shape: tuple[int, int],
    device: torch.device,
) -> tuple[object, float]:
    model.eval()
    label_map = torch.zeros(gt_shape, dtype=torch.long)
    start_time = time.time()

    with torch.no_grad():
        for inputs, coords in scene_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            predicted = predicted.cpu() + 1
            label_map[coords[:, 0], coords[:, 1]] = predicted

    elapsed = time.time() - start_time
    return label_map.numpy(), elapsed


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Evaluate HSLiNet Early Fusion model on the Trento dataset.")
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--checkpoint", type=Path, default=defaults.checkpoint_path)
    parser.add_argument("--patch-size", type=int, default=defaults.patch_size)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--output-dim", type=int, default=defaults.output_dim)
    parser.add_argument("--delta-param-init", type=float, default=defaults.delta_param_init)
    parser.add_argument("--normalize-method", choices=["minmax", "zscore", "none"], default=defaults.normalize_method)
    parser.add_argument("--plots-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-pad-patches", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--save-map", action="store_true")
    parser.add_argument("--predict-background", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    data = prepare_trento_dataloaders(
        data_dir=args.data_dir,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
        seed=args.seed,
        normalize_method=args.normalize_method,
        augment=not args.no_augment,
        pad_patches=not args.no_pad_patches,
    )

    model = build_early_fusion_model(
        patch_size=args.patch_size,
        in_channels=64,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        delta_param_init=args.delta_param_init,
        num_classes=6,
    ).to(device)
    model.load_state_dict(load_model_state(args.checkpoint, device))

    metrics, elapsed = evaluate_model(model, data.test_loader, device)
    print_metrics(metrics, elapsed)

    if not args.no_plots:
        cm_plot_path = args.plots_dir / f"confusion_matrix_p{args.patch_size}.png"
        plot_confusion_matrix(metrics["confusion_matrix"], cm_plot_path)
        print(f"Confusion matrix plot saved to {cm_plot_path}")

    if args.save_map:
        scene_loader, gt = prepare_trento_scene_loader(
            data_dir=args.data_dir,
            patch_size=args.patch_size,
            scaler=data.scaler,
            batch_size=args.batch_size,
            normalize_method=args.normalize_method,
            pad_patches=not args.no_pad_patches,
            predict_background=args.predict_background,
        )
        label_map, map_time = predict_scene_map(model, scene_loader, gt.shape, device)
        map_path = args.plots_dir / f"classification_map_p{args.patch_size}.png"
        gt_path = args.plots_dir / "ground_truth_map.png"
        save_label_map(label_map, map_path, title="Trento Predicted Classification Map")
        save_label_map(gt, gt_path, title="Trento Ground Truth Map")
        print(f"Classification map saved to {map_path}")
        print(f"Ground truth map saved to {gt_path}")
        print(f"Scene prediction time: {map_time:.2f} seconds")


if __name__ == "__main__":
    main()
