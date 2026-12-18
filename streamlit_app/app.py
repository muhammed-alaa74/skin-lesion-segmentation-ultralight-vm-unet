from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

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
    image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        prob = torch.sigmoid(model(x.unsqueeze(0)))[0, 0].numpy()
    return np.asarray(image), prob >= 0.5


def overlay(image, mask):
    # Paint the predicted lesion red on top of the photo
    out = image.astype(float)
    out[mask] = 0.6 * out[mask] + 0.4 * np.array([255, 0, 0])
    return out.astype(np.uint8)


st.set_page_config(page_title="Skin Lesion Segmentation", layout="wide")
st.title("Skin Lesion Segmentation")
st.write("UltraLight VM-UNet (only 49,976 parameters) trained on ISIC 2018. Upload a skin photo to get the lesion mask.")
st.caption("Course project demo. Not a medical tool.")

if not WEIGHTS.exists():
    st.error("Model weights not found. Put `best.pth` in the `weights/` folder.")
    st.stop()

file = st.file_uploader("Skin image", type=["jpg", "jpeg", "png"])
if file is not None:
    image, mask = predict(load_model(), Image.open(file))
    col1, col2, col3 = st.columns(3)
    col1.image(image, caption="Input (256x256)")
    col2.image(mask.astype(np.uint8) * 255, caption="Predicted mask")
    col3.image(overlay(image, mask), caption="Overlay")
    st.metric("Lesion area", f"{100 * mask.mean():.1f}% of the image")
