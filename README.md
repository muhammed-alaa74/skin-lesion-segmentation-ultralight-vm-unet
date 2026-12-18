# UltraLight VM-UNet — Skin Lesion Segmentation (ISIC 2018)

A simple PyTorch re-implementation of **UltraLight VM-UNet** (Wu et al., *Patterns*, 2025) for skin-lesion segmentation on ISIC 2018 Task 1.
The whole model has only **49,976 parameters (≈ 0.05M)** and reaches **0.876 Dice** on our test split.

This was done as a Deep Learning course project. It is a simplified re-implementation, **not** the official code (see [Differences](#differences-from-the-paper)).

![Architecture](images/architecture.png)

## Results

Test set: 520 images, metrics computed over all test pixels, threshold 0.5.

| Metric | Ours | Paper |
|---|---|---|
| DSC (Dice) | 0.8761 | 0.8940 |
| IoU | 0.7795 | 0.8056 |
| Accuracy | 0.9488 | 0.9558 |
| Sensitivity | 0.8829 | 0.8680 |
| Specificity | 0.9658 | 0.9781 |
| Precision | 0.8695 | 0.9197 |
| Parameters | 49,976 (0.050M) | 0.049M |
| GFLOPs | 0.066 (approx.) | 0.060 |
| Checkpoint size | 231.7 KB | 229.1 KB |

- We are 1.8 Dice points below the paper, with almost the same model size.
- Our Sensitivity is higher but Precision is lower: the model tends to draw the lesion slightly too large.
- Mean per-image Dice is 0.8592 and the median is 0.9078. A few hard images pull the mean down.
- Inference takes about 6.4 ms per image on a Kaggle GPU.

![Confusion matrix and metrics](images/confusion_matrix_and_metrics.png)

| | |
|---|---|
| ![Training curves](images/training_curves.png) | ![Per-image Dice](images/per_image_dice.png) |

![Segmentation examples](images/segmentation_examples.png)

Columns: image, ground truth, prediction, boundary overlay (green = truth, red = prediction), error map.

![Paper comparison](images/paper_comparison.png)

> One run, one seed. Early stopping ended training at epoch 31 (best epoch 16, validation Dice 0.8835).
> Our guess for the gap to the paper is early stopping while the learning rate was still high, the simplified Mamba/Bridge, and a different random split. We did not test these.

## What the model does

- **Input:** RGB image 256×256. **Output:** a 256×256 lesion mask (1 = lesion, 0 = skin).
- **Encoder:** 3 convolution blocks, then 3 **PVM layers**. **Decoder:** 3 PVM layers, then 2 convolution blocks. Channels are `[8, 16, 24, 32, 48, 64]`.
- **PVM layer (Parallel Vision Mamba):** split the channels into 4 groups and run one Mamba on all groups. Fewer channels per Mamba means far fewer parameters.
- **Bridge:** spatial attention then channel attention on the skip connections.

## Setup

| | |
|---|---|
| Data | ISIC 2018 Task 1, 2,594 image-mask pairs |
| Split | 70 / 10 / 20 → 1,815 train / 259 val / 520 test (random, seed 42) |
| Preprocessing | resize to 256×256 (image bilinear, mask nearest), mask `> 127`, pixels `/ 255` |
| Augmentation (train only) | horizontal flip, vertical flip (p = 0.5 each), rotation in [-30°, 30°] |
| Loss | BCE + Dice |
| Optimizer | AdamW, lr 1e-3 |
| Scheduler | Cosine annealing to 1e-5 over 250 epochs, stepped every batch |
| Batch size / max epochs | 8 / 250 |
| Early stopping | validation Dice, patience 15 |

## Run it

The notebook was run on **Kaggle**.

1. Create a Kaggle notebook and upload `ultralight-vm-unet.ipynb`.
2. Add the dataset [ISIC 2018 Task 1 segmentation data](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation).
3. Turn on a GPU and press **Run All**.

Loading and resizing the images takes about 12 minutes, and training takes about 27 s per epoch.

To run locally, install `requirements.txt`, download the dataset, and set `DATA_DIR` in the first code cell to the folder that contains the `ISIC_*.jpg` and `ISIC_*_segmentation.png` files.

## Streamlit demo

Upload a skin photo and the app draws a green outline around the lesion. You can switch the view to a red overlay or the plain mask.

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

The app needs the trained weights in `weights/best.pth` (the `best.pth` file saved by the notebook, 232 KB).

## Differences from the paper

- The Mamba block is written in plain PyTorch (no `mamba_ssm`), so it runs without special CUDA builds.
- The Bridge is simplified: one 7×7 spatial-attention convolution per level.
- Early stopping is our addition; it is not in the paper's reported training settings.
- The exact image IDs in each split may differ from the paper, because its random seed is not given.

## Repository structure

```
├── ultralight-vm-unet.ipynb   # the full project: data, model, training, results (outputs included)
├── streamlit_app/             # demo app (app.py) and the model code (model.py)
├── weights/                   # best.pth goes here
├── images/                    # figures used in this README
├── requirements.txt           # for the notebook
└── README.md
```

## References

1. Wu et al., *UltraLight VM-UNet: Parallel Vision Mamba significantly reduces parameters for skin lesion segmentation*, Patterns 6, 101298, 2025. https://doi.org/10.1016/j.patter.2025.101298
2. Official implementation: https://github.com/wurenkai/UltraLight-VM-UNet
3. ISIC 2018 Task 1 data on Kaggle: https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation

This project is not affiliated with the authors of the paper.
