from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from config import TrainConfig
from data import prepare_trento_dataloaders
from model import build_early_fusion_model
from test import evaluate_model
from util import get_device, print_metrics, save_checkpoint, set_seed
from visualization import plot_confusion_matrix, plot_training_history


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    patience: int,
) -> tuple[torch.nn.Module, dict[str, object]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_model_wts = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0
    start_time = time.time()
    history: dict[str, object] = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item() * inputs.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}")

        if epoch_val_loss < best_val_loss:
            print(f"Validation Loss Decreased({best_val_loss:.6f}--->{epoch_val_loss:.6f}) Saving The Model")
            best_val_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if no_improve_epochs > patience:
            print("Early stopping!")
            break

    model.load_state_dict(best_model_wts)
    elapsed = time.time() - start_time
    print(f"Finished training. Total training time: {elapsed:.2f} seconds")
    history["best_val_loss"] = best_val_loss
    history["train_time"] = elapsed
    return model, history


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train HSLiNet Early Fusion model on the Trento dataset.")
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--patch-size", type=int, default=defaults.patch_size)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--output-dim", type=int, default=defaults.output_dim)
    parser.add_argument("--delta-param-init", type=float, default=defaults.delta_param_init)
    parser.add_argument("--checkpoint-dir", type=Path, default=defaults.checkpoint_dir)
    parser.add_argument("--plots-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--normalize-method", choices=["minmax", "zscore", "none"], default=defaults.normalize_method)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-pad-patches", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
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
    print(f"Train shape: {data.train_shape}")
    print(f"Val shape: {data.val_shape}")
    print(f"Test shape: {data.test_shape}")

    model = build_early_fusion_model(
        patch_size=args.patch_size,
        in_channels=64,
        hidden_dim=args.hidden_dim,
        output_dim=args.output_dim,
        delta_param_init=args.delta_param_init,
        num_classes=6,
    ).to(device)

    model, history = train_model(
        model=model,
        train_loader=data.train_loader,
        val_loader=data.val_loader,
        device=device,
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
    )

    checkpoint_path = args.checkpoint_dir / f"Early_fusionp{args.patch_size}_trento_model_state_dict.pth"
    save_checkpoint(
        model,
        checkpoint_path,
        {
            "patch_size": args.patch_size,
            "hidden_dim": args.hidden_dim,
            "output_dim": args.output_dim,
            "delta_param_init": args.delta_param_init,
            "history": history,
        },
    )
    print(f"Model saved to {checkpoint_path}")

    if not args.no_plots:
        loss_plot_path = args.plots_dir / f"train_loss_p{args.patch_size}.png"
        plot_training_history(history, loss_plot_path)
        print(f"Training loss plot saved to {loss_plot_path}")

    if not args.skip_test:
        metrics, elapsed = evaluate_model(model, data.test_loader, device)
        print_metrics(metrics, elapsed)
        if not args.no_plots:
            cm_plot_path = args.plots_dir / f"confusion_matrix_p{args.patch_size}.png"
            plot_confusion_matrix(metrics["confusion_matrix"], cm_plot_path)
            print(f"Confusion matrix plot saved to {cm_plot_path}")


if __name__ == "__main__":
    main()
