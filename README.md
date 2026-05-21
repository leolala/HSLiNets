# HSLiNet Trento Python Version

This folder contains a Python module split from the original notebook for the Trento dataset.

## Files

- `data.py`: reads `Trento/*.mat`, normalizes HSI/LiDAR data, extracts patches, splits train/test data, augments training samples, and creates DataLoaders.
- `model.py`: HSLiNet Early Fusion model.
- `train.py`: training entry point with early stopping and checkpoint saving.
- `test.py`: checkpoint evaluation entry point.
- `util.py`: seed setup, device selection, metrics, checkpoint helpers.
- `config.py`: default configuration values.
- `visualization.py`: training curves, confusion matrix, and Trento label-map plotting.

## Install

The current PyTorch build used by this project expects NumPy 1.x, so keep NumPy below 2:

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py --data-dir Trento --patch-size 11 --epochs 100
```

The checkpoint is saved by default to:

```text
checkpoints/Early_fusionp11_trento_model_state_dict.pth
```

Training also saves a loss curve to:

```text
outputs/train_loss_p11.png
```

## Test

```bash
python test.py --data-dir Trento --patch-size 11 --checkpoint checkpoints/Early_fusionp11_trento_model_state_dict.pth
```

Testing saves a confusion matrix plot to:

```text
outputs/confusion_matrix_p11.png
```

To also save the full Trento predicted classification map and the ground-truth map:

```bash
python test.py --data-dir Trento --patch-size 11 --checkpoint checkpoints/Early_fusionp11_trento_model_state_dict.pth --save-map
```
