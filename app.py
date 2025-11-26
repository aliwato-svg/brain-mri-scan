import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import streamlit as st

# ============================================
# CONFIG
# ============================================
IMAGE_SIZE = (224, 224)

# Local filenames (same folder as this app.py)
PTH_PATH = "best_dinov2_segmentor.pth"
PKL_PATH = "best_dinov2_segmentor_state_dict.pkl"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================
# MODEL DEFINITION (EXACTLY AS TRAINING)
# ============================================
class DINOv2Segmentor(nn.Module):
    def __init__(self, dinov2_model, num_classes=1, feature_dim=384):
        """
        DINOv2 Segmentation Model
        """
        super(DINOv2Segmentor, self).__init__()

        self.dinov2 = dinov2_model

        # Decoder: must match training script 1:1
        self.decoder = nn.Sequential(
            nn.Conv2d(feature_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            nn.Conv2d(32, num_classes, kernel_size=1)
        )

    def forward(self, x):
        batch_size = x.shape[0]

        # Extract features from DINOv2 (frozen)
        with torch.no_grad():
            features_dict = self.dinov2.forward_features(x)
            features = features_dict['x_norm_patchtokens']  # (B, num_patches, 384)

        num_patches = features.shape[1]
        patch_size = int(num_patches ** 0.5)

        features = features.transpose(1, 2).reshape(
            batch_size, 384, patch_size, patch_size
        )

        output = self.decoder(features)
        output = F.interpolate(
            output, size=IMAGE_SIZE, mode='bilinear', align_corners=True
        )
        return output


# ============================================
# PREPROCESSING (ImageNet normalization)
# ============================================
def preprocess_pil_image(pil_img: Image.Image) -> torch.Tensor:
    """
    Preprocess uploaded image for DINOv2 model.
    """
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    pil_img = pil_img.resize(IMAGE_SIZE, Image.BILINEAR)
    img = np.array(pil_img).astype(np.float32) / 255.0  # [0,1]

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std

    img = img.transpose(2, 0, 1)  # HWC -> CHW
    tensor = torch.from_numpy(img).unsqueeze(0)  # (1, 3, H, W)
    return tensor


# ============================================
# LOAD MODEL + WEIGHTS
# ============================================
@st.cache_resource
def load_model():
    st.write("Loading DINOv2 backbone from torch.hub (needs internet first time)...")
    dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')
    dinov2_vits14 = dinov2_vits14.to(device)

    for p in dinov2_vits14.parameters():
        p.requires_grad = False
    dinov2_vits14.eval()

    model = DINOv2Segmentor(
        dinov2_vits14, num_classes=1, feature_dim=384
    ).to(device)

    # Load trained weights
    if os.path.exists(PTH_PATH):
        checkpoint = torch.load(PTH_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        st.success(f"Loaded weights from {PTH_PATH}")
        st.write(
            f"Epoch: {checkpoint.get('epoch', 'N/A')}, "
            f"Best Dice: {checkpoint.get('best_dice', 0):.4f}"
        )
    elif os.path.exists(PKL_PATH):
        with open(PKL_PATH, "rb") as f:
            state_dict = pickle.load(f)
        model.load_state_dict(state_dict)
        st.success(f"Loaded weights from {PKL_PATH} (state_dict only)")
    else:
        st.error("No trained weights found in current folder.")
        st.stop()

    model.eval()
    return model


# ============================================
# INFERENCE HELPERS
# ============================================
def predict_mask_from_pil(model, pil_img, threshold: float = 0.5):
    model.eval()
    tensor = preprocess_pil_image(pil_img).to(device)

    with torch.no_grad():
        if device.type == "cuda":
            with torch.cuda.amp.autocast():
                output = model(tensor)
        else:
            output = model(tensor)

        prob_map = torch.sigmoid(output)[0, 0].cpu().numpy()
        pred_mask = (prob_map > threshold).astype(np.uint8)

    return pred_mask, prob_map


def create_overlay(pil_img, pred_mask):
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    pil_img = pil_img.resize(IMAGE_SIZE, Image.BILINEAR)
    base = np.array(pil_img).astype(np.float32)

    base = (base - base.min()) / (base.max() - base.min() + 1e-6)
    base = (base * 255).astype(np.uint8)

    overlay = base.copy()
    overlay[pred_mask > 0] = [255, 0, 0]  # red tumor
    return overlay


# ============================================
# STREAMLIT UI
# ============================================
st.set_page_config(page_title="Brain Tumor Segmentation - DINOv2", layout="wide")

st.title("🧠 Brain Tumor Segmentation with DINOv2")
st.write(
    "Upload one or more MRI slices and the model will predict the tumor mask "
    "using your trained DINOv2-based segmentor."
)
st.warning("This is a research/educational tool, not for clinical diagnosis.")

with st.sidebar:
    st.header("Model & Settings")
    model = load_model()
    threshold = st.slider(
        "Segmentation Threshold", 0.1, 0.9, 0.5, 0.05
    )
    st.caption(
        "Pixels with confidence above this threshold are classified as tumor."
    )

# ============================================
# MULTI-FILE UPLOAD + SUMMARY TABLE
# ============================================
uploaded_files = st.file_uploader(
    "Upload one or more MRI images (tif / png / jpg / jpeg)",
    type=["tif", "tiff", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    results = []

    with st.spinner("Running segmentation on uploaded scans..."):
        for uploaded_file in uploaded_files:
            pil_img = Image.open(uploaded_file)

            # run model
            pred_mask, confidence = predict_mask_from_pil(
                model, pil_img, threshold=threshold
            )
            overlay = create_overlay(pil_img, pred_mask)

            tumor_pixels = int(pred_mask.sum())
            tumor_detected = tumor_pixels > 0

            # store everything we need
            results.append(
                {
                    "name": uploaded_file.name,
                    "pil_img": pil_img,
                    "pred_mask": pred_mask,
                    "overlay": overlay,
                    "confidence": confidence,
                    "tumor_detected": tumor_detected,
                    "tumor_pixels": tumor_pixels,
                }
            )

    # -----------------------------
    # SUMMARY TABLE
    # -----------------------------
    st.subheader("Summary for all uploaded scans")

    table_rows = []
    for r in results:
        if r["tumor_detected"]:
            mean_tumor_conf = r["confidence"][r["pred_mask"] == 1].mean()
            mean_tumor_conf_str = f"{mean_tumor_conf:.3f}"
        else:
            mean_tumor_conf_str = "-"

        table_rows.append(
            {
                "File": r["name"],
                "Tumor detected": "Yes" if r["tumor_detected"] else "No",
                "Tumor pixels": r["tumor_pixels"],
                "Mean confidence (all pixels)": f"{r['confidence'].mean():.3f}",
                "Mean confidence (tumor pixels)": mean_tumor_conf_str,
            }
        )

    st.table(table_rows)

    # -----------------------------
    # DETAIL VIEWER FOR ONE SCAN
    # -----------------------------
    st.subheader("Inspect a single scan")

    file_names = [r["name"] for r in results]
    selected_name = st.selectbox("Choose a file to view", file_names)

    selected = next(r for r in results if r["name"] == selected_name)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original Image")
        st.image(selected["pil_img"], use_container_width=True, clamp=True)

    with col2:
        st.subheader("Predicted Mask")
        st.image(
            selected["pred_mask"] * 255,
            use_container_width=True,
            clamp=True,
            caption="Binary mask",
        )

    with col3:
        st.subheader("Overlay")
        st.image(
            selected["overlay"],
            use_container_width=True,
            caption="Red = predicted tumor",
        )

    st.markdown("### Confidence Summary (selected scan)")
    if selected["tumor_detected"]:
        st.write(
            f"- Mean confidence (all pixels): "
            f"**{selected['confidence'].mean():.3f}**  \n"
            f"- Mean confidence (predicted tumor pixels): "
            f"**{selected['confidence'][selected['pred_mask'] == 1].mean():.3f}**"
        )
    else:
        st.write(
            f"- Mean confidence (all pixels): "
            f"**{selected['confidence'].mean():.3f}**"
        )
        st.write("- No pixels predicted as tumor at this threshold.")
else:
    st.info("👆 Upload one or more MRI slices to get started.")

