from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Brain tumor segmentation",
    page_icon=":material/radiology:",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
SAMPLES_DIR = BASE_DIR / "samples"
SCORES_PATH = BASE_DIR / "scores_and_predictions.csv"
MODEL_PATH = BASE_DIR / "best_model.pth"


@st.cache_data
def load_scores(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


@st.cache_data
def load_sample_images(samples_dir: Path) -> list[Path]:
    if not samples_dir.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in samples_dir.iterdir() if p.suffix.lower() in exts)


def build_image_stats(img: Image.Image) -> dict[str, str]:
    arr = np.array(img.convert("L"))
    return {
        "Resolution": f"{img.width} × {img.height} px",
        "Color mode": img.mode,
        "Mean intensity": f"{arr.mean():.1f}",
        "Intensity range": f"{arr.min()} – {arr.max()}",
    }


st.title(":material/radiology: Brain tumor segmentation")
st.caption(
    "Lightweight Streamlit interface for inspecting MRI samples and evaluation metrics. "
    "No ML frameworks are installed in this environment."
)

with st.sidebar:
    st.subheader("Workspace status")
    if MODEL_PATH.exists():
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        st.success(f"Model checkpoint found ({size_mb:.1f} MB)", title="best_model.pth")
    else:
        st.warning("Model checkpoint not found at project root.", title="best_model.pth")

    st.info(
        "Running in **UI-only mode**. Connect your existing inference pipeline to "
        "`run_segmentation()` in `app.py` when ready.",
        title="Inference",
    )

    st.divider()
    st.caption("Project files")
    st.markdown(
        "- `best_model.pth`\n"
        "- `brain_tumor_segmentation_v2.ipynb`\n"
        "- `scores_and_predictions.csv`\n"
        "- `samples/`"
    )

view = st.segmented_control(
    "Section",
    options=["MRI viewer", "Evaluation metrics"],
    default="MRI viewer",
    label_visibility="collapsed",
)

if view == "MRI viewer":
    st.subheader("MRI sample inspector")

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
                st.markdown("**Inference settings (UI preview)**")
                threshold = st.slider(
                    "Segmentation threshold",
                    min_value=0.1,
                    max_value=0.9,
                    value=0.5,
                    step=0.05,
                    help="Threshold to pass to your model post-processing once wired up.",
                )
                overlay_alpha = st.slider(
                    "Mask overlay opacity",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.45,
                    step=0.05,
                )
                _ = (threshold, overlay_alpha)

    with col_viewer:
        if selected_image is not None:
            left, right = st.columns(2, gap="medium")
            with left:
                with st.container(border=True):
                    st.markdown(f"**Input scan — `{selected_name}`**")
                    st.image(
                        selected_image,
                        width="stretch",
                        alt=f"Input brain MRI scan {selected_name}",
                    )
            with right:
                with st.container(border=True):
                    st.markdown("**Predicted mask (ready to connect)**")
                    st.info(
                        "Model inference is disabled in UI-only mode. "
                        "Wire your existing `best_model.pth` inference function here to "
                        "display the segmentation mask and overlay.",
                        icon=":material/neurology:",
                    )
        else:
            st.info("Select a sample scan or upload an MRI image to preview it.")

else:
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
