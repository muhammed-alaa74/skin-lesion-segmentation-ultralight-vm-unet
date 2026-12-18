<div align="center">

# Skin Lesion Segmentation with a 50K-Parameter Mamba Network

**UltraLight VM-UNet re-implemented from a 2025 *Patterns* paper, trained on ISIC 2018, and deployed as a live web app that runs on a plain CPU.**

<sub>By <a href="https://github.com/muhammed-alaa74">Muhammed El-Meligy</a></sub>

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://skin-lesion-segmentation-v1.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-live-FF4B4B?logo=streamlit&logoColor=white)

| Parameters | Model file | Compute | CPU speed | Dice (test) |
|:---:|:---:|:---:|:---:|:---:|
| **49,976** | **232 KB** | **0.066 GFLOPs** | **~40 ms / image** | **0.876** |

</div>

## Try it

**[Open the live demo](https://skin-lesion-segmentation-v1.streamlit.app/)**: upload a skin photo and the model finds the lesion and marks its border. Choose how to see the result: a **contour**, a **tinted overlay** or a **binary mask**, and adjust the probability threshold. (It runs on free hosting, so if it was idle it may need a few seconds to wake up.)

<img src="images/app_demo.png" alt="Live app: source image, contour, tinted overlay and binary mask" width="100%">

*Real output of the live app on a 4288 × 2848 px dermoscopy image, shown with the demo's threshold set to 0.70. The threshold is adjustable in the app; all metrics below use the standard 0.5.*

## Why this is interesting

Finding the exact border of a skin lesion is the first step for dermoscopy tools that measure size, shape and border irregularity. Most segmentation networks need millions of parameters and a GPU. Devices and clinics often have neither.

This project shows that a network with **about 0.2% of the parameters of VM-UNet** (27.4M in the paper) still segments lesions well:

- **Fits anywhere:** the whole model is 232 KB, smaller than one phone photo.
- **No GPU needed:** about 40 ms per image on a 2-core cloud CPU (56 ms on a single thread, measured with batch size 1 at 256×256). The live demo itself runs on CPU.
- **Private by design:** a model this small can run next to the camera, so patient images do not have to leave the device.

## Results

Test set of 520 images from ISIC 2018 Task 1, metrics over all test pixels, threshold 0.5.

| Metric | This project | Paper |
|---|:---:|:---:|
| Dice (DSC) | 0.8761 | 0.8940 |
| IoU | 0.7795 | 0.8056 |
| Sensitivity | 0.8829 | 0.8680 |
| Specificity | 0.9658 | 0.9781 |
| Precision | 0.8695 | 0.9197 |
| Accuracy | 0.9488 | 0.9558 |
| Parameters | 49,976 | 0.049M |
| Checkpoint | 231.7 KB | 229.1 KB |

Within 1.8 Dice points of the paper, with the same model size, from a single training run. Sensitivity (0.883) is higher than the paper's (0.868): the model prefers to cover the whole lesion rather than miss part of it. The cost is that it sometimes draws the border slightly too wide.

![Paper comparison](images/paper_comparison.png)

<p align="center"><img src="images/segmentation_examples.png" alt="Segmentation examples on the test set" width="640"></p>

*Green = ground truth, red = prediction. Error map: green = correct, red = extra, blue = missed. The last row shows the hardest case: a very large lesion with a fuzzy border, which the model under-segments.*

<details>
<summary><b>More evaluation plots</b> (confusion matrix, training curves, per-image scores)</summary>

![Confusion matrix and metrics](images/confusion_matrix_and_metrics.png)

![Training curves](images/training_curves.png)

![Per-image Dice](images/per_image_dice.png)

Mean per-image Dice is 0.859 and the median is 0.908: most images are segmented very well and a small number of hard images pull the mean down.
</details>

## How it works

<p align="center"><img src="images/architecture.png" alt="Model architecture" width="640"></p>

- **U-Net with 6 stages** and channels `[8, 16, 24, 32, 48, 64]`: 3 convolution stages followed by 3 **PVM layers** in the encoder, and the mirror image in the decoder.
- **PVM layer (Parallel Vision Mamba):** the channels are split into 4 groups and one shared Mamba block processes all groups. This is where the huge parameter saving comes from.
- **Mamba from scratch:** the state-space "memory" `h[t] = a[t]·h[t-1] + b[t]` is computed with a parallel scan in plain PyTorch, so no custom CUDA package is needed. It matches a step-by-step loop to float precision.
- **Bridge:** spatial and channel attention on the skip connections.

## What this project covers

- Rebuilding the full model, loss, metrics and training pipeline from the paper in PyTorch.
- Built the data pipeline: 2,594 image-mask pairs, a 70/10/20 split with a fixed seed, and augmentation applied identically to the image and the mask.
- Trained with AdamW, cosine learning-rate decay and early stopping on validation Dice.
- Evaluated honestly on a held-out test set and compared against the paper's numbers.
- Checked the model's size, compute and CPU speed, then shipped it as a **live Streamlit app**.

## Limitations

Research demo, **not a medical device and not clinically validated.**

- Trained and tested only on ISIC 2018 dermoscopy images. We did not run external validation (for example on PH2, as the paper does), so results on other cameras or clinics are unknown.
- Public skin datasets are known to under-represent darker skin tones. We did not measure performance across skin tones.
- One training run with one seed, so we cannot give a confidence interval.
- Our Mamba and Bridge are simplified PyTorch versions, and early stopping is our addition. The exact image IDs in each split may also differ from the paper's.

## Next steps

- External validation on PH2.
- Several seeds, and fairness checks across skin tones.
- Export to ONNX / TFLite and measure speed on real edge hardware.
- Try boundary-aware losses for large lesions with fuzzy borders.

## Run it

**The app locally**
```bash
git clone https://github.com/muhammed-alaa74/skin-lesion-segmentation-ultralight-vm-unet.git
cd skin-lesion-segmentation-ultralight-vm-unet
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```
The trained weights are already in `weights/best.pth`.

**Retrain on Kaggle**

1. Upload `ultralight-vm-unet.ipynb` to a Kaggle notebook.
2. Add the dataset [ISIC 2018 Task 1 segmentation data](https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation) and turn on a GPU.
3. Press **Run All**. Loading the images takes about 12 minutes and each epoch about 27 seconds.

## Repository

```
├── ultralight-vm-unet.ipynb   # data, model, training, evaluation (outputs included)
├── streamlit_app/             # live demo (app.py) and the model code (model.py)
├── weights/best.pth           # trained weights, 232 KB
├── images/                    # figures used in this README
└── requirements.txt           # for the notebook
```

## References

1. Wu et al., *UltraLight VM-UNet: Parallel Vision Mamba significantly reduces parameters for skin lesion segmentation*, Patterns 6, 101298, 2025. https://doi.org/10.1016/j.patter.2025.101298
2. Official implementation: https://github.com/wurenkai/UltraLight-VM-UNet
3. ISIC 2018 Task 1 data: https://www.kaggle.com/datasets/tschandl/isic2018-challenge-task1-data-segmentation

Not affiliated with the authors of the paper.

---

<div align="center">

### Built by Muhammed El-Meligy

[![GitHub](https://img.shields.io/badge/GitHub-muhammed--alaa74-181717?logo=github&logoColor=white)](https://github.com/muhammed-alaa74)

</div>
