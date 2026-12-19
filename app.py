from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import segmentation_models_pytorch as smp
import streamlit as st
import torch

st.set_page_config(
    page_title="Brain tumor segmentation",
    page_icon=":material/radiology:",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
SAMPLES_DIR = BASE_DIR / "samples"
SCORES_PATH = BASE_DIR / "scores_and_predictions.csv"
MODEL_PATH = BASE_DIR / "best_model.pth"

ENCODER = "efficientnet-b4"
ENCODER_WEIGHTS = "imagenet"
IMG_SIZE = 320


@st.cache_data
def load_scores(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_sample_images(samples_dir: Path) -> list[Path]:
    if not samples_dir.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in samples_dir.iterdir() if p.suffix.lower() in exts)


@st.cache_resource
def load_model(model_path: str) -> torch.nn.Module:
    loaded = torch.load(model_path, map_location="cpu", weights_only=False)
    if isinstance(loaded, dict):
        state_dict = loaded
    else:
        state_dict = loaded.state_dict()
    model = smp.UnetPlusPlus(
        encoder_name=ENCODER,
        encoder_weights=None,
        classes=1,
        activation="sigmoid",
        decoder_attention_type="scse",
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


@st.cache_resource
def get_preprocessing_fn():
    return smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)


def crop_brain_contour(image_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crops the image to the largest brain contour, returning crop and bbox (x, y, w, h)."""
    orig_h, orig_w = image_rgb.shape[:2]
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]

    if len(cnts) > 0:
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if w > 0 and h > 0:
            return image_rgb[y : y + h, x : x + w], (x, y, w, h)

    return image_rgb, (0, 0, orig_w, orig_h)


def run_segmentation(
    model: torch.nn.Module,
    pil_image: Image.Image,
    threshold: float = 0.5,
    use_tta: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Runs CPU inference and returns (binary_mask_uint8, prob_map_float32, tumor_fraction)."""
    image_rgb = np.array(pil_image.convert("RGB"))
    orig_h, orig_w = image_rgb.shape[:2]

    cropped, (x, y, w, h) = crop_brain_contour(image_rgb)
    resized = cv2.resize(cropped, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    preprocessing_fn = get_preprocessing_fn()
    preprocessed = preprocessing_fn(resized).astype(np.float32)
    tensor = torch.from_numpy(preprocessed.transpose(2, 0, 1)).unsqueeze(0)

    with torch.no_grad():
        pred = model(tensor)
        if use_tta:
            tensor_flip = torch.flip(tensor, dims=[3])
            pred_flip = model(tensor_flip)
            pred_flip = torch.flip(pred_flip, dims=[3])
            pred = (pred + pred_flip) / 2.0

    prob_small = pred.squeeze().cpu().numpy()
    prob_crop = cv2.resize(prob_small, (w, h), interpolation=cv2.INTER_LINEAR)

    full_prob = np.zeros((orig_h, orig_w), dtype=np.float32)
    full_prob[y : y + h, x : x + w] = prob_crop

    binary_mask = (full_prob > threshold).astype(np.uint8)
    tumor_fraction = float(binary_mask.mean())
    return binary_mask, full_prob, tumor_fraction


def make_overlay(image_rgb: np.ndarray, binary_mask: np.ndarray, alpha: float) -> np.ndarray:
    """Blends a red tumor highlight mask onto the RGB MRI image."""
    overlay = image_rgb.astype(np.float32).copy()
    mask_bool = binary_mask > 0
    if np.any(mask_bool) and alpha > 0:
        color = np.array([239.0, 68.0, 68.0], dtype=np.float32)  # Red highlight
        overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * color
    return np.clip(overlay, 0, 255).astype(np.uint8)


def build_image_stats(img: Image.Image) -> dict[str, str]:
    arr = np.array(img.convert("L"))
    return {
        "Resolution": f"{img.width} × {img.height} px",
        "Color mode": img.mode,
        "Mean intensity": f"{arr.mean():.1f}",
        "Intensity range": f"{arr.min()} – {arr.max()}",
    }


st.title(":material/radiology: Brain tumor segmentation")
st.caption("CPU-based PyTorch inference (U-Net++ / EfficientNet-B4) for brain MRI segmentation and evaluation.")

with st.sidebar:
    st.subheader("Workspace status")
    if MODEL_PATH.exists():
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        st.success(f"Model checkpoint loaded on CPU ({size_mb:.1f} MB)", title="best_model.pth")
    else:
        st.error("Model checkpoint not found at project root.", title="best_model.pth")

    st.divider()
    st.caption("Project files")
    st.markdown(
        "- `best_model.pth`\n"
        "- `brain_tumor_segmentation_v2.ipynb`\n"
        "- `scores_and_predictions.csv`\n"
        "- `samples/`"
    )

LEADERBOARD_DATA = [
    {"Rank": 1, "Group": "BBA", "Mean Accuracy": 0.996259, "Mean F1-Score": 0.863559},
    {"Rank": 2, "Group": "Oum Elbaouaki", "Mean Accuracy": 0.995623, "Mean F1-Score": 0.851597},
    {"Rank": 3, "Group": "Sidi Belabbes", "Mean Accuracy": 0.995403, "Mean F1-Score": 0.843658},
    {"Rank": 4, "Group": "Eloued", "Mean Accuracy": 0.995100, "Mean F1-Score": 0.835416},
    {"Rank": 5, "Group": "Saida", "Mean Accuracy": 0.994753, "Mean F1-Score": 0.826697},
    {"Rank": 6, "Group": "Algiers ENSIA", "Mean Accuracy": 0.994602, "Mean F1-Score": 0.812376},
    {"Rank": 7, "Group": "Bechar", "Mean Accuracy": 0.994211, "Mean F1-Score": 0.790564},
    {"Rank": 8, "Group": "Khenchela", "Mean Accuracy": 0.988743, "Mean F1-Score": 0.709527},
    {"Rank": 9, "Group": "Laghouat ENS", "Mean Accuracy": 0.979399, "Mean F1-Score": 0.280524},
    {"Rank": 10, "Group": "Taref", "Mean Accuracy": 0.968053, "Mean F1-Score": 0.005407},
    {"Rank": 11, "Group": "Laghouat Univ", "Mean Accuracy": 0.000000, "Mean F1-Score": 0.000000},
    {"Rank": 12, "Group": "Souk Ahras", "Mean Accuracy": 0.000000, "Mean F1-Score": 0.000000},
]

view = st.segmented_control(
    "Section",
    options=["MRI viewer", "Evaluation metrics", "Leaderboard"],
    default="MRI viewer",
    label_visibility="collapsed",
)

if view == "MRI viewer":
    st.subheader("MRI segmentation")

    sample_files = load_sample_images(SAMPLES_DIR)
    col_controls, col_viewer = st.columns([1, 2], gap="large")

    with col_controls:
        with st.container(border=True):
            source_mode = st.segmented_control(
                "Image source",
                options=["Sample scan", "Upload file"],
                default="Sample scan",
            )

            selected_image: Image.Image | None = None
            selected_name: str = ""

            if source_mode == "Sample scan":
                if sample_files:
                    choice = st.selectbox(
                        "Choose a sample MRI",
                        options=sample_files,
                        format_func=lambda p: p.name,
                    )
                    selected_image = Image.open(choice)
                    selected_name = choice.name
                else:
                    st.warning("No sample images found in `samples/`.")
            else:
                uploaded = st.file_uploader(
                    "Upload an MRI scan",
                    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                )
                if uploaded is not None:
                    selected_image = Image.open(uploaded)
                    selected_name = uploaded.name

            if selected_image is not None:
                st.divider()
                st.markdown("**Image metadata**")
                stats = build_image_stats(selected_image)
                for label, value in stats.items():
                    st.text(f"{label}: {value}")

                st.divider()
                st.markdown("**Inference settings**")
                threshold = st.slider(
                    "Segmentation threshold",
                    min_value=0.1,
                    max_value=0.9,
                    value=0.5,
                    step=0.05,
                )
                overlay_alpha = st.slider(
                    "Mask overlay opacity",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.45,
                    step=0.05,
                )
                use_tta = st.toggle(
                    "Horizontal flip TTA",
                    value=True,
                    help="Averages the prediction with a horizontally flipped pass.",
                )

    with col_viewer:
        if selected_image is not None and MODEL_PATH.exists():
            with st.spinner("Running segmentation on CPU..."):
                model = load_model(str(MODEL_PATH))
                binary_mask, _prob_map, tumor_fraction = run_segmentation(
                    model,
                    selected_image,
                    threshold=threshold,
                    use_tta=use_tta,
                )
                image_rgb = np.array(selected_image.convert("RGB"))
                overlay_img = make_overlay(image_rgb, binary_mask, overlay_alpha)
                mask_pil = Image.fromarray(binary_mask * 255)

            m_left, m_right = st.columns(2)
            with m_left:
                with st.container(border=True):
                    st.metric("Predicted tumor area", f"{tumor_fraction * 100:.2f}%")
            with m_right:
                buf = BytesIO()
                mask_pil.save(buf, format="PNG")
                with st.container(border=True):
                    st.download_button(
                        "Download mask PNG",
                        data=buf.getvalue(),
                        file_name=f"mask_{Path(selected_name).stem}.png",
                        mime="image/png",
                        icon=":material/download:",
                        width="stretch",
                    )

            left, right = st.columns(2, gap="medium")
            with left:
                with st.container(border=True):
                    st.markdown(f"**Overlay — `{selected_name}`**")
                    st.image(
                        overlay_img,
                        width="stretch",
                        alt=f"Brain MRI scan {selected_name} with predicted tumor mask overlay",
                    )
            with right:
                with st.container(border=True):
                    st.markdown("**Predicted binary mask**")
                    st.image(
                        mask_pil,
                        width="stretch",
                        alt=f"Binary predicted tumor segmentation mask for {selected_name}",
                    )
        elif selected_image is not None:
            st.error("`best_model.pth` not found in the project root.")
        else:
            st.info("Select a sample scan or upload an MRI image to run segmentation.")

elif view == "Evaluation metrics":
    st.subheader("Evaluation metrics")

    if not SCORES_PATH.exists():
        st.error(f"Could not find `{SCORES_PATH.name}` in the project root.")
    else:
        df = load_scores(SCORES_PATH)

        datasets = sorted(df["dataset"].dropna().unique().tolist())
        selected_datasets = st.pills(
            "Dataset split",
            options=datasets,
            default=datasets,
            selection_mode="multi",
        )

        filtered = df[df["dataset"].isin(selected_datasets)] if selected_datasets else df

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            with st.container(border=True):
                st.metric("Images", f"{len(filtered):,}")
        with m2:
            with st.container(border=True):
                val = filtered["iou"].mean()
                st.metric("Mean IoU", f"{val:.4f}" if pd.notna(val) else "—")
        with m3:
            with st.container(border=True):
                val = filtered["f1"].mean()
                st.metric("Mean F1 (Dice)", f"{val:.4f}" if pd.notna(val) else "—")
        with m4:
            with st.container(border=True):
                val = filtered["accuracy"].mean()
                st.metric("Mean accuracy", f"{val:.4f}" if pd.notna(val) else "—")

        st.divider()

        chart_col1, chart_col2 = st.columns(2, gap="large")
        with chart_col1:
            st.markdown("**IoU distribution**")
            iou_vals = filtered["iou"].dropna().clip(0, 1)
            if iou_vals.empty:
                st.caption("No IoU scores available for the selected split.")
            else:
                iou_bins = pd.cut(iou_vals, bins=10).value_counts().sort_index()
                iou_chart = pd.DataFrame(
                    {"IoU range": [str(interval) for interval in iou_bins.index], "Count": iou_bins.values}
                ).set_index("IoU range")
                st.bar_chart(
                    iou_chart,
                    width="stretch",
                    alt="Histogram showing the distribution of IoU scores across evaluated MRI scans",
                )

        with chart_col2:
            st.markdown("**F1 (Dice) distribution**")
            f1_vals = filtered["f1"].dropna().clip(0, 1)
            if f1_vals.empty:
                st.caption("No F1 scores available for the selected split.")
            else:
                f1_bins = pd.cut(f1_vals, bins=10).value_counts().sort_index()
                f1_chart = pd.DataFrame(
                    {"F1 range": [str(interval) for interval in f1_bins.index], "Count": f1_bins.values}
                ).set_index("F1 range")
                st.bar_chart(
                    f1_chart,
                    width="stretch",
                    alt="Histogram showing the distribution of F1 Dice scores across evaluated MRI scans",
                )

        st.divider()
        st.markdown("**Per-image scores**")

        search = st.text_input("Filter by image ID", placeholder="e.g. 510.png")
        table_df = filtered
        if search.strip():
            table_df = table_df[table_df["image_id"].astype(str).str.contains(search.strip(), case=False, na=False)]

        st.dataframe(
            table_df.sort_values("f1", ascending=False),
            width="stretch",
            hide_index=True,
            alt="Table of per-image segmentation evaluation scores including IoU, F1, and accuracy",
        )

else:
    st.subheader("Final competition leaderboard")
    lb_df = pd.DataFrame(LEADERBOARD_DATA)
    bechar = lb_df[lb_df["Group"] == "Bechar"].iloc[0]
    first_f1 = lb_df["Mean F1-Score"].max()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric("Team Bechar rank", f"#{int(bechar['Rank'])} / {len(lb_df)}")
    with c2:
        with st.container(border=True):
            st.metric("Mean F1-Score", f"{bechar['Mean F1-Score']:.6f}")
    with c3:
        with st.container(border=True):
            st.metric("Mean Accuracy", f"{bechar['Mean Accuracy']:.6f}")
    with c4:
        with st.container(border=True):
            st.metric("Gap to 1st (F1)", f"{bechar['Mean F1-Score'] - first_f1:.6f}")

    st.divider()

    def highlight_bechar(row: pd.Series) -> list[str]:
        if row["Group"] == "Bechar":
            return ["background-color: #DBEAFE; color: #1E3A8A; font-weight: 600"] * len(row)
        return [""] * len(row)

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        st.markdown("**Standings**")
        st.dataframe(
            lb_df.style.apply(highlight_bechar, axis=1).format(
                {"Mean Accuracy": "{:.6f}", "Mean F1-Score": "{:.6f}"}
            ),
            width="stretch",
            hide_index=True,
            alt="Final competition leaderboard with Team Bechar highlighted in 7th place",
        )
    with right:
        st.markdown("**Mean F1-Score by team**")
        chart_df = lb_df.set_index("Group")[["Mean F1-Score"]]
        st.bar_chart(
            chart_df,
            width="stretch",
            alt="Bar chart comparing mean F1-Score across all 12 competition teams",
        )
