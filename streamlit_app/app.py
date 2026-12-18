from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from model import UltraLightVMUNet


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
WEIGHTS = Path(__file__).parent.parent / "weights" / "best.pth"
IMG_SIZE = 256
PREVIEW_SIZE = (1000, 1000)

st.set_page_config(
    page_title="DERM / ARCHIVE — Imaging Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Visual identity — archival medical journal meets a modern imaging workstation
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');

    :root {
        --paper: #F0EADB;
        --paper-light: #FAF7EF;
        --paper-deep: #E5DCCB;
        --ink: #29372F;
        --forest: #2B4035;
        --forest-soft: #526B59;
        --muted: #797768;
        --line: #D8CDBB;
        --brass: #B08B5C;
        --brass-light: #D2B88E;
        --clay: #865A50;
        --white: #FFFDF8;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: var(--paper);
        color: var(--ink);
    }
    [data-testid="stHeader"] {
        background: rgba(241, 235, 221, 0.92);
    }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
        max-width: 1420px;
        padding-top: 2.1rem;
        padding-bottom: 3.5rem;
    }
    #MainMenu, footer { visibility: hidden; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--forest);
        border-right: 1px solid rgba(213,184,135,.22);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.7rem; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] span {
        color: #EAE2D2;
    }
    .side-brand {
        padding: 8px 0 22px;
        border-bottom: 1px solid rgba(213,184,135,.32);
        margin-bottom: 25px;
    }
    .side-brand-mark {
        color: var(--brass-light);
        font-family: 'Playfair Display', serif;
        font-size: 2.15rem;
        line-height: 1;
        letter-spacing: -.06em;
    }
    .side-brand-sub {
        color: #BDB9A9;
        font: 400 .58rem 'DM Mono', monospace;
        letter-spacing: .17em;
        margin-top: 9px;
    }
    .side-label {
        color: var(--brass-light);
        font: 400 .60rem 'DM Mono', monospace;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin: 23px 0 10px;
    }
    .side-copy {
        color: #E5DFD1;
        font-size: .83rem;
        line-height: 1.75;
    }
    .side-stat {
        border-top: 1px solid rgba(213,184,135,.25);
        padding: 11px 0 9px;
        display: flex;
        justify-content: space-between;
        gap: 10px;
        font-size: .76rem;
    }
    .side-stat span:first-child { color: #BDB9A9; }
    .side-stat span:last-child {
        color: #F5E9D4;
        font-family: 'DM Mono', monospace;
    }
    .paper-card .side-stat span:first-child { color: var(--muted); }
    .paper-card .side-stat span:last-child { color: var(--forest); }
    .side-notice {
        border: 1px solid rgba(213,184,135,.36);
        background: rgba(255,255,255,.045);
        padding: 13px 14px;
        margin-top: 25px;
        color: #E7DCC8;
        font-size: .72rem;
        line-height: 1.65;
    }

    /* Main masthead */
    .masthead {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        padding-bottom: 13px;
        border-bottom: 1px solid var(--line);
        color: var(--muted);
        font: 400 .62rem 'DM Mono', monospace;
        letter-spacing: .13em;
        text-transform: uppercase;
    }
    .masthead-right { color: var(--forest-soft); white-space: nowrap; }
    .status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        background: #71866B;
        border-radius: 50%;
        margin-right: 8px;
        box-shadow: 0 0 0 3px rgba(113,134,107,.14);
    }
    .hero {
        padding: 43px 0 32px;
        display: grid;
        grid-template-columns: minmax(0, 1fr) 190px;
        gap: 35px;
        align-items: end;
        border-bottom: 1px solid var(--line);
    }
    .eyebrow {
        color: var(--clay);
        font: 400 .63rem 'DM Mono', monospace;
        letter-spacing: .19em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .hero h1 {
        color: var(--ink);
        font: 400 clamp(2.65rem, 5.7vw, 5.05rem)/1.02 'Playfair Display', Georgia, serif;
        letter-spacing: -.055em;
        margin: 0;
    }
    .hero h1 em { color: var(--clay); font-weight: 400; }
    .hero-copy {
        max-width: 620px;
        color: #706F63;
        font-size: .95rem;
        line-height: 1.75;
        margin-top: 20px;
    }
    .hero-stamp {
        justify-self: end;
        width: 160px;
        height: 160px;
        border: 1px solid var(--brass);
        outline: 1px solid rgba(173,135,85,.55);
        outline-offset: 5px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-direction: column;
        text-align: center;
        color: var(--forest);
        transform: rotate(-8deg);
    }
    .stamp-symbol { font: 2.2rem 'Playfair Display', serif; line-height: 1; color: var(--clay); }
    .stamp-main { font: 400 .63rem 'DM Mono', monospace; letter-spacing: .14em; margin-top: 8px; }
    .stamp-small { font: .55rem 'DM Mono', monospace; letter-spacing: .1em; color: var(--muted); margin-top: 5px; }

    .section-kicker {
        color: var(--clay);
        font: 400 .62rem 'DM Mono', monospace;
        letter-spacing: .17em;
        text-transform: uppercase;
        margin: 30px 0 13px;
    }
    .section-title {
        color: var(--ink);
        font: 400 1.72rem 'Playfair Display', Georgia, serif;
        letter-spacing: -.025em;
        margin: 0 0 7px;
    }
    .section-description {
        color: var(--muted);
        font-size: .84rem;
        line-height: 1.65;
        margin-bottom: 18px;
    }
    .paper-card {
        background: var(--paper-light);
        border: 1px solid var(--line);
        padding: 21px 22px;
        min-height: 100%;
    }
    .card-overline {
        color: var(--clay);
        font: 400 .60rem 'DM Mono', monospace;
        letter-spacing: .15em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .card-heading {
        color: var(--ink);
        font: 400 1.30rem 'Playfair Display', serif;
        margin-bottom: 7px;
    }
    .card-copy {
        color: var(--muted);
        font-size: .78rem;
        line-height: 1.7;
    }
    .protocol-row {
        display: flex;
        gap: 12px;
        border-top: 1px solid var(--line);
        padding: 11px 0;
        align-items: baseline;
    }
    .protocol-number {
        color: var(--brass);
        font: 400 .70rem 'DM Mono', monospace;
    }
    .protocol-text {
        color: var(--ink);
        font-size: .78rem;
        line-height: 1.5;
    }
    .protocol-text small { color: var(--muted); display: block; margin-top: 2px; }

    /* Streamlit uploader and controls */
    [data-testid="stFileUploader"] {
        background: var(--paper-light);
        border: 1px solid var(--line);
        padding: 15px;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #F5F0E6;
        border: 1px dashed #B79C77;
        border-radius: 2px;
        min-height: 155px;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--forest-soft);
        background: #F0EBDD;
    }
    [data-testid="stFileUploaderDropzone"] button {
        border: 1px solid var(--forest) !important;
        border-radius: 0 !important;
        color: var(--forest) !important;
        background: transparent !important;
        font: 400 .70rem 'DM Sans', sans-serif !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {
        color: var(--muted) !important;
    }
    .stRadio > label, .stSlider > label {
        color: var(--forest) !important;
        font: 400 .72rem 'DM Mono', monospace !important;
        letter-spacing: .10em;
        text-transform: uppercase;
    }
    [data-testid="stSlider"] {
        background: var(--paper-light);
        border: 1px solid var(--brass);
        padding: 19px 22px 13px;
        min-height: 116px;
    }
    [data-testid="stSlider"] [data-baseweb="slider"] {
        padding-top: 12px;
        padding-bottom: 8px;
    }
    [data-testid="stSlider"] [role="slider"] {
        width: 23px !important;
        height: 23px !important;
        background: var(--forest) !important;
        border: 3px solid var(--paper-light) !important;
        box-shadow: 0 0 0 1px var(--forest) !important;
    }
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
        font-size: .78rem;
    }
    .threshold-readout {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 12px;
        margin-top: 10px;
        padding-top: 9px;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font: 400 .58rem 'DM Mono', monospace;
        letter-spacing: .10em;
        text-transform: uppercase;
    }
    .threshold-readout strong {
        color: var(--clay);
        font: 400 1.45rem 'Playfair Display', Georgia, serif;
        letter-spacing: 0;
    }
    /* Rendering-mode buttons: avoid BaseWeb radio label styling differences. */
    [data-testid="stButton"] > button[kind="primary"] {
        background: #2B4035 !important;
        color: #FFFDF8 !important;
        border: 1px solid #2B4035 !important;
        border-radius: 2px !important;
        min-height: 48px;
        font: 600 .82rem 'DM Sans', sans-serif !important;
        letter-spacing: .015em;
        box-shadow: inset 0 0 0 1px rgba(210,184,142,.35) !important;
    }
    [data-testid="stButton"] > button[kind="secondary"] {
        background: #FBF8F1 !important;
        color: #29372F !important;
        border: 1px solid #B9AD98 !important;
        border-radius: 2px !important;
        min-height: 48px;
        font: 600 .82rem 'DM Sans', sans-serif !important;
        letter-spacing: .015em;
        box-shadow: none !important;
    }
    [data-testid="stButton"] > button[kind="secondary"]:hover {
        background: #EEE5D7 !important;
        color: #29372F !important;
        border-color: #865A50 !important;
    }
    [data-testid="stButton"] > button[kind="primary"]:hover {
        background: #354D40 !important;
        color: #FFFDF8 !important;
        border-color: #354D40 !important;
    }
    [data-testid="stButton"] > button:focus-visible {
        outline: 2px solid #B08B5C !important;
        outline-offset: 2px;
    }

    /* Compact, numbered view selector: three small archival step buttons. */
    .mode-step-heading {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 12px;
        margin: 20px 0 9px;
    }
    .mode-step-heading .mode-step-title {
        color: var(--clay);
        font: 400 .60rem 'DM Mono', monospace;
        letter-spacing: .15em;
        text-transform: uppercase;
    }
    .mode-step-heading .mode-step-note {
        color: var(--muted);
        font: 400 .55rem 'DM Mono', monospace;
        letter-spacing: .10em;
        text-transform: uppercase;
    }
    div[class*="st-key-render_mode_"] [data-testid="stButton"] {
        display: flex;
        justify-content: center;
    }
    div[class*="st-key-render_mode_"] [data-testid="stButton"] > button {
        width: 100% !important;
        max-width: 224px !important;
        min-height: 42px !important;
        padding: .42rem .55rem !important;
        border-radius: 3px !important;
        font: 500 .72rem 'DM Sans', sans-serif !important;
        letter-spacing: .015em !important;
        line-height: 1.2 !important;
        transition: background .18s ease, border-color .18s ease, transform .18s ease;
    }
    div[class*="st-key-render_mode_"] [data-testid="stButton"] > button[kind="primary"] {
        background: #2B4035 !important;
        color: #FFFDF8 !important;
        border: 1px solid #2B4035 !important;
        box-shadow: inset 0 0 0 1px rgba(210,184,142,.28) !important;
    }
    div[class*="st-key-render_mode_"] [data-testid="stButton"] > button[kind="secondary"] {
        background: #F8F4EA !important;
        color: #29372F !important;
        border: 1px solid #CFC2AD !important;
        box-shadow: 0 1px 2px rgba(41,55,47,.04) !important;
    }
    div[class*="st-key-render_mode_"] [data-testid="stButton"] > button[kind="secondary"]:hover {
        background: #EEE5D7 !important;
        color: #29372F !important;
        border-color: #A98258 !important;
        transform: translateY(-1px);
    }
    div[class*="st-key-render_mode_"] [data-testid="stButton"] > button[kind="primary"]:hover {
        background: #354D40 !important;
        color: #FFFDF8 !important;
        border-color: #354D40 !important;
        transform: translateY(-1px);
    }

    /* Results */
    .result-header {
        display: flex;
        justify-content: space-between;
        align-items: end;
        gap: 15px;
        border-bottom: 1px solid var(--line);
        padding-bottom: 13px;
        margin: 35px 0 18px;
    }
    .result-index { color: var(--clay); font: 400 .60rem 'DM Mono', monospace; letter-spacing: .15em; }
    .result-title { color: var(--ink); font: 400 1.72rem 'Playfair Display', serif; margin-top: 5px; }
    .result-meta { color: var(--muted); font: .62rem 'DM Mono', monospace; letter-spacing: .08em; text-align: right; }
    .image-label {
        display: flex;
        justify-content: space-between;
        color: var(--forest);
        font: 400 .60rem 'DM Mono', monospace;
        letter-spacing: .13em;
        text-transform: uppercase;
        padding: 9px 0;
        border-top: 1px solid var(--line);
    }
    [data-testid="stImage"] {
        background: var(--paper-light);
        border: 1px solid var(--line);
        padding: 7px;
    }
    [data-testid="stMetric"] {
        background: var(--paper-light);
        border: 1px solid var(--line);
        padding: 15px 17px;
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted) !important;
        font: 400 .60rem 'DM Mono', monospace !important;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: var(--forest) !important;
        font: 400 1.72rem 'Playfair Display', serif !important;
    }
    .interpretation-note {
        border-left: 3px solid var(--brass);
        background: #EAE1D1;
        padding: 12px 15px;
        color: #625E51;
        font-size: .76rem;
        line-height: 1.65;
        margin: 15px 0 18px;
    }
    .empty-state {
        background: var(--paper-light);
        border: 1px dashed #BFAE94;
        padding: 35px 25px;
        text-align: center;
        margin-top: 16px;
    }
    .empty-symbol { color: var(--brass); font: 2.3rem 'Playfair Display', serif; }
    .empty-title { color: var(--ink); font: 400 1.38rem 'Playfair Display', serif; margin: 8px 0; }
    .empty-copy { color: var(--muted); font-size: .8rem; line-height: 1.7; max-width: 430px; margin: auto; }
    .footer-line {
        border-top: 1px solid var(--line);
        margin-top: 48px;
        padding-top: 14px;
        display: flex;
        justify-content: space-between;
        gap: 15px;
        color: var(--muted);
        font: .58rem 'DM Mono', monospace;
        letter-spacing: .1em;
        text-transform: uppercase;
    }

    .stButton > button, .stDownloadButton > button {
        background: var(--forest) !important;
        color: #F7F0E4 !important;
        border: 1px solid var(--forest) !important;
        border-radius: 0 !important;
        padding: .58rem 1rem !important;
        font: 400 .73rem 'DM Sans', sans-serif !important;
        letter-spacing: .04em;
        transition: all .2s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: var(--clay) !important;
        border-color: var(--clay) !important;
        color: white !important;
    }
    [data-testid="stAlert"] { border-radius: 0; }

    @media (max-width: 760px) {
        .hero { grid-template-columns: 1fr; padding-top: 30px; }
        .hero-stamp { display: none; }
        .masthead { align-items: flex-start; flex-direction: column; gap: 7px; }
        .footer-line { flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Model and image helpers — inference preprocessing is kept identical to training
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    model = UltraLightVMUNet()
    state = torch.load(WEIGHTS, map_location="cpu")
    # Support checkpoints saved either as a raw state_dict or a wrapped dictionary.
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    return model.eval()


def predict(model, image):
    """Return a 256x256 lesion-probability map using the original preprocessing."""
    small = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    array = np.asarray(small).copy()
    tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    with torch.no_grad():
        output = model(tensor.unsqueeze(0))
        return torch.sigmoid(output)[0, 0].cpu().numpy()


def grow(mask):
    """Expand a boolean mask by one pixel in the four cardinal directions."""
    padded = np.pad(mask, 1)
    return (
        padded[1:-1, 1:-1]
        | padded[:-2, 1:-1]
        | padded[2:, 1:-1]
        | padded[1:-1, :-2]
        | padded[1:-1, 2:]
    )


def dilate(mask, iterations=1):
    """Expand a binary mask evenly in all directions."""
    result = mask.astype(bool)
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        height, width = result.shape
        expanded = np.zeros_like(result, dtype=bool)
        for row in range(3):
            for col in range(3):
                expanded |= padded[row : row + height, col : col + width]
        result = expanded
    return result


def make_outline(image, mask):
    """Draw a bold, warm vermilion contour around the predicted lesion."""
    edge = mask & grow(~mask)
    # Three dilation passes create a clearly visible contour at preview size.
    thick_edge = dilate(edge, iterations=3)
    result = image.copy()
    result[thick_edge] = (190, 76, 60)
    return result


def make_overlay(image, mask):
    result = image.astype(np.float32).copy()
    tint = np.array([138, 81, 72], dtype=np.float32)  # muted oxblood
    result[mask] = 0.62 * result[mask] + 0.38 * tint
    return np.clip(result, 0, 255).astype(np.uint8)


def make_binary_mask(mask):
    result = np.zeros((*mask.shape, 3), dtype=np.uint8)
    result[:] = (38, 59, 50)
    result[mask] = (213, 184, 135)
    return result


def png_bytes(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def set_rendering_mode(mode: str) -> None:
    """Remember the selected preview style across Streamlit reruns."""
    st.session_state["rendering_mode"] = mode


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
            <div class="side-brand-mark">DERM /<br>ARCHIVE</div>
            <div class="side-brand-sub">CUTANEOUS IMAGING STUDIO</div>
        </div>
        <div class="side-label">The instrument</div>
        <div class="side-copy">
            A focused image-analysis workspace designed to map visible lesion regions
            with a lightweight segmentation network.
        </div>
        <div class="side-label">Model record</div>
        <div class="side-stat"><span>Architecture</span><span>VM-UNet</span></div>
        <div class="side-stat"><span>Parameters</span><span>49,976</span></div>
        <div class="side-stat"><span>Input field</span><span>256 × 256</span></div>
        <div class="side-stat"><span>Training set</span><span>ISIC 2018</span></div>
        <div class="side-label">Reading the result</div>
        <div class="side-copy">
            The highlighted region is the model's pixel-level segmentation output.
            Coverage is calculated from the predicted mask, not from a clinical
            measurement.
        </div>
        <div class="side-notice">
            <strong>Research interface</strong><br>
            This project is for technical demonstration and educational use. It is
            not a diagnostic system and must not be used to make medical decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Main page
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="masthead">
        <span>Dermatological imaging · Research series 01</span>
        <span class="masthead-right"><i class="status-dot"></i>Imaging desk / ready</span>
    </div>
    <div class="hero">
        <div>
            <div class="eyebrow">A study in visual precision · Est. MMXXVI</div>
            <h1>Skin, seen<br><em>with precision.</em></h1>
            <div class="hero-copy">
                An archival-inspired workspace for skin-lesion segmentation.
                Submit a clinical photograph, inspect the model's predicted region,
                and review the result in a clear visual format.
            </div>
        </div>
        <div class="hero-stamp">
            <div class="stamp-symbol">✳</div>
            <div class="stamp-main">DERM / LAB</div>
            <div class="stamp-small">IMAGE REGISTER · αʹ</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-kicker">αʹ — Image intake</div>', unsafe_allow_html=True)

upload_col, protocol_col = st.columns([1.25, 0.75], gap="large")
with upload_col:
    st.markdown('<div class="section-title">Begin with an image.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Upload a JPG or PNG photograph to generate a pixel-level segmentation preview.</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose a skin photograph",
        type=["jpg", "jpeg", "png"],
        help="For this model, the uploaded image is resized to 256 × 256 pixels before inference.",
        label_visibility="collapsed",
    )

with protocol_col:
    st.markdown(
        """
        <div class="paper-card">
            <div class="card-overline">The examination protocol</div>
            <div class="card-heading">Three steps. One clear view.</div>
            <div class="protocol-row">
                <div class="protocol-number">αʹ</div>
                <div class="protocol-text">Submit image<small>JPG or PNG format</small></div>
            </div>
            <div class="protocol-row">
                <div class="protocol-number">βʹ</div>
                <div class="protocol-text">Run segmentation<small>UltraLight VM-UNet inference</small></div>
            </div>
            <div class="protocol-row">
                <div class="protocol-number">γʹ</div>
                <div class="protocol-text">Inspect & export<small>Review the mask and save a PNG</small></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Model availability
# -----------------------------------------------------------------------------
if not WEIGHTS.is_file():
    st.error(
        "Model weights were not found. Place `best.pth` inside the project's `weights/` folder."
    )
    st.stop()


# -----------------------------------------------------------------------------
# Inference and results
# -----------------------------------------------------------------------------
if uploaded_file is None:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-symbol">⌁</div>
            <div class="empty-title">The image register is waiting.</div>
            <div class="empty-copy">
                Your workspace is ready. Add a photograph above to begin the analysis
                and reveal the model's predicted segmentation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    try:
        uploaded_file.seek(0)
        original = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    except Exception:
        st.error("This image could not be opened. Please try a valid JPG or PNG file.")
        st.stop()

    original_size = original.size
    preview = original.copy()
    preview.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
    image_array = np.asarray(preview)

    try:
        with st.spinner("Examining image patterns…"):
            model = load_model()
            probability = predict(model, original)
    except Exception as error:
        st.error("The model could not complete inference. Check the model architecture and checkpoint.")
        st.caption(f"Technical detail: {error}")
        st.stop()

    # Resize the probability map to the displayed image dimensions before applying the threshold.
    probability_image = Image.fromarray(probability.astype(np.float32), mode="F")
    probability_preview = np.asarray(
        probability_image.resize(preview.size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    st.markdown('<div class="section-kicker">βʹ — Segmentation review</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Read the mapped region.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-description">Adjust the decision threshold and choose how the predicted area is displayed.</div>',
        unsafe_allow_html=True,
    )

    control_col, meta_col = st.columns([1.25, 0.75], gap="large")
    with control_col:
        threshold = st.slider(
            "Segmentation threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            format="%.2f",
            help="Pixels with a predicted probability at or above this value are included in the mask.",
        )
        st.markdown(
            f'<div class="threshold-readout"><span>Current decision threshold</span><strong>{threshold:.2f}</strong></div>',
            unsafe_allow_html=True,
        )
    with meta_col:
        st.markdown(
            f"""
            <div class="paper-card" style="padding:14px 17px; min-height:0;">
                <div class="card-overline">Image record</div>
                <div class="side-stat"><span>Original dimensions</span><span>{original_size[0]} × {original_size[1]}</span></div>
                <div class="side-stat"><span>Model input</span><span>256 × 256</span></div>
                <div class="side-stat"><span>Decision threshold</span><span>{threshold:.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    mask = probability_preview >= threshold
    outline_view = make_outline(image_array, mask)
    overlay_view = make_overlay(image_array, mask)
    binary_view = make_binary_mask(mask)

    view_names = {
        "Contour": outline_view,
        "Tinted overlay": overlay_view,
        "Binary mask": binary_view,
    }
    st.markdown(
        '<div class="mode-step-heading">'
        '<span class="mode-step-title">Choose a rendering mode</span>'
        '<span class="mode-step-note">Three views · Select one</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    view_options = list(view_names.keys())
    step_markers = {"Contour": "αʹ", "Tinted overlay": "βʹ", "Binary mask": "γʹ"}
    if "rendering_mode" not in st.session_state:
        st.session_state["rendering_mode"] = "Contour"
    selected_view = st.session_state["rendering_mode"]
    mode_columns = st.columns(3, gap="small")
    for column, mode in zip(mode_columns, view_options):
        with column:
            is_selected = selected_view == mode
            marker = step_markers[mode]
            button_label = f"✓  {marker}  ·  {mode}" if is_selected else f"{marker}  ·  {mode}"
            st.button(
                button_label,
                key=f"render_mode_{mode.lower().replace(' ', '_')}",
                type="primary" if is_selected else "secondary",
                use_container_width=True,
                on_click=set_rendering_mode,
                args=(mode,),
            )
    selected_view = st.session_state["rendering_mode"]

    st.markdown(
        f"""
        <div class="result-header">
            <div>
                <div class="result-index">PLATE αʹ / OUTPUT COMPARISON</div>
                <div class="result-title">Segmentation plate</div>
            </div>
            <div class="result-meta">{original_size[0]} × {original_size[1]} PX<br>THRESHOLD {threshold:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    image_col, output_col = st.columns(2, gap="large")
    with image_col:
        st.markdown('<div class="image-label"><span>αʹ / Source image</span><span>Original</span></div>', unsafe_allow_html=True)
        st.image(image_array, use_container_width=True)
    with output_col:
        st.markdown(
            f'<div class="image-label"><span>βʹ / Model output</span><span>{selected_view}</span></div>',
            unsafe_allow_html=True,
        )
        st.image(view_names[selected_view], use_container_width=True)

    coverage = float(mask.mean() * 100.0)
    foreground_pixels = int(mask.sum())
    total_pixels = int(mask.size)

    st.markdown('<div class="section-kicker">γʹ — Measurement notes</div>', unsafe_allow_html=True)
    metric_a, metric_b, metric_c = st.columns(3, gap="medium")
    metric_a.metric("Predicted region coverage", f"{coverage:.2f}%")
    metric_b.metric("Foreground pixels", f"{foreground_pixels:,}")
    metric_c.metric("Preview resolution", f"{preview.width} × {preview.height}")

    if foreground_pixels:
        st.markdown(
            """
            <div class="interpretation-note">
                <strong>Reading this measurement.</strong> Region coverage is the share of
                preview pixels classified as part of the segmented region at the selected
                threshold. It is a model-output statistic, not a measurement of lesion size
                in the physical world and not an assessment of risk.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("No pixels were included in the mask at this threshold. Try lowering the threshold to inspect the prediction.")

    download_col, spacer_col = st.columns([0.42, 0.58])
    with download_col:
        output_bytes = png_bytes(view_names[selected_view])
        safe_stem = Path(uploaded_file.name).stem[:60] or "skin-image"
        st.download_button(
            label="↓  Download current view",
            data=output_bytes,
            file_name=f"{safe_stem}_{selected_view.lower().replace(' ', '-')}.png",
            mime="image/png",
            use_container_width=True,
        )


# -----------------------------------------------------------------------------
# Footer
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-line">
        <span>DERM / ARCHIVE · Imaging research interface</span>
        <span>UltraLight VM-UNet · ISIC 2018</span>
        <span>For research demonstration only</span>
    </div>
    """,
    unsafe_allow_html=True,
)
