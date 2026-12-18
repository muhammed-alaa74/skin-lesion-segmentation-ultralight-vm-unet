from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from model import UltraLightVMUNet

WEIGHTS = Path(__file__).parent.parent / "weights" / "best.pth"
IMG_SIZE = 256


@st.cache_resource
def load_model():
    model = UltraLightVMUNet()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return model.eval()


def predict(model, image):
    # Same preprocessing as training: RGB, 256x256 (bilinear), pixels / 255
    small = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(small).copy()).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        return torch.sigmoid(model(x.unsqueeze(0)))[0, 0].numpy()   # lesion probability per pixel


def grow(m):
    # Make a boolean mask 1 pixel bigger in every direction
    p = np.pad(m, 1)
    return p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def outline(image, mask):
    # Green line around the lesion: mask pixels that touch the skin, made 3 pixels thick
    border = mask & grow(~mask)
    out = image.copy()
    out[grow(border)] = (0, 255, 0)
    return out


def red_overlay(image, mask):
    out = image.astype(float)
    out[mask] = 0.6 * out[mask] + 0.4 * np.array([255, 0, 0])
    return out.astype(np.uint8)


st.set_page_config(page_title="Skin Lesion Segmentation", layout="wide")
st.title("Skin Lesion Segmentation")
st.write("UltraLight VM-UNet (only 49,976 parameters) trained on ISIC 2018. Upload a skin photo and the model draws a line around the lesion.")
st.caption("Course project demo. Not a medical tool.")

if not WEIGHTS.exists():
    st.error("Model weights not found. Put `best.pth` in the `weights/` folder.")
    st.stop()

file = st.file_uploader("Skin image", type=["jpg", "jpeg", "png"])
if file is not None:
    original = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    prob = predict(load_model(), original)

    # Show everything at the photo's own shape (max 800 px), not the 256x256 the model sees
    shown = original.copy()
    shown.thumbnail((800, 800))
    image = np.asarray(shown)
    mask = np.asarray(Image.fromarray(prob).resize(shown.size, Image.Resampling.BILINEAR)) >= 0.5

    views = {
        "Outline": outline(image, mask),
        "Red overlay": red_overlay(image, mask),
        "Mask only": mask.astype(np.uint8) * 255,
    }
    view = st.radio("View", list(views), horizontal=True)

    col1, col2 = st.columns(2)
    col1.image(image, caption="Input")
    col2.image(views[view], caption=view)

    if mask.any():
        st.metric("Lesion area", f"{100 * mask.mean():.1f}% of the image")
    else:
        st.warning("No lesion found in this image.")
