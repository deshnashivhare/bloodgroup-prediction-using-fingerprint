"""
Interactive Streamlit Web Application for Blood Group Prediction Using Fingerprints.
Includes live fingerprint upload, CLAHE ridge enhancement preview, confidence distributions,
dataset explorer, evaluation metrics dashboard, and academic medical disclaimers.
"""

import sys
from pathlib import Path
import io

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import cv2

from src.config import (
    MODELS_DIR,
    OUTPUTS_DIR,
    DATASET_DIR,
    DISCLAIMER_TEXT,
    CLASSES_ABO,
    CLASSES_8,
    IMAGE_SIZE,
)
from src.preprocessing import (
    to_grayscale,
    apply_clahe,
    resize_image,
    preprocess_pipeline,
    compute_hog_features,
    validate_fingerprint_image,
)
from src.baseline_model import BaselineClassifier
from src.cnn_model import CNNTrainer


# Streamlit Page Config
st.set_page_config(
    page_title="Blood Group Prediction from Fingerprints",
    page_icon="🩸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #b30000;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .disclaimer-box {
        background-color: #fff3cd;
        border-left: 6px solid #ffeeba;
        padding: 14px 18px;
        border-radius: 4px;
        margin-bottom: 20px;
        color: #856404;
        font-size: 0.95rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border: 2px solid #ced4da;
        border-radius: 10px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .blood-badge {
        font-size: 3.5rem;
        font-weight: 800;
        color: #b30000;
        margin: 10px 0;
    }
    .confidence-text {
        font-size: 1.2rem;
        color: #28a745;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Medical Disclaimer
st.markdown(f"""
<div class="disclaimer-box">
    <strong>⚠️ ACADEMIC RESEARCH NOTICE & MEDICAL DISCLAIMER:</strong><br>
    {DISCLAIMER_TEXT}
</div>
""", unsafe_allow_html=True)


# Sidebar controls
st.sidebar.image("https://img.icons8.com/fluency/96/fingerprint.png", width=80)
st.sidebar.title("Configuration")

task_mode = st.sidebar.radio(
    "Target Blood Group Classification:",
    options=["ABO (4 Classes: A, B, AB, O)", "ABO + Rh Factor (8 Classes)"],
    index=0,
)
target_type = "abo" if "ABO (" in task_mode else "8class"

model_choice = st.sidebar.selectbox(
    "Prediction Model:",
    options=["Random Forest (HOG + Texture)", "FingerprintCNN (Deep Learning)"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Information")
st.sidebar.info("""
**Institution:** Medi-Caps University, Indore  
**Program:** B.Tech Computer Science & Engineering  
**Students:**  
• Charvi Sharma (EN23CS301273)  
• Deeksha Gupta (EN23CS301291)  
• Deshna Shivhare (EN23CS301300)  
**Supervisor:** Prof. Ashish K. Kumawat
""")


# Tabs
tab_predict, tab_dataset, tab_metrics, tab_about = st.tabs([
    "🔬 Live Prediction & Inspection",
    "📁 Dataset Explorer",
    "📊 Model Performance & Evaluation",
    "📖 Research & Academic Context"
])


# ----------------------------------------------------------------------
# TAB 1: Live Prediction
# ----------------------------------------------------------------------
with tab_predict:
    st.markdown('<div class="main-header">Blood Group Prediction Using Fingerprints</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a fingerprint scan (.BMP, .PNG, .JPG) to analyze ridge patterns and estimate blood group.</div>', unsafe_allow_html=True)

    col_input, col_display = st.columns([1, 2])

    with col_input:
        st.subheader("1. Input Fingerprint")
        input_source = st.radio("Choose input method:", ["Upload Image File", "Select Sample from Dataset"])
        
        uploaded_image = None
        if input_source == "Upload Image File":
            uploaded_file = st.file_uploader(
                "Choose a fingerprint file",
                type=["bmp", "png", "jpg", "jpeg"],
                help="Recommended resolution: 128x128 or higher, grayscale or color",
            )
            if uploaded_file is not None:
                uploaded_image = Image.open(uploaded_file)
        else:
            sample_dir = DATASET_DIR
            if sample_dir.exists():
                sample_files = []
                for folder in sorted(sample_dir.iterdir()):
                    if folder.is_dir():
                        for f in sorted(folder.glob("*.BMP"))[:3]:
                            sample_files.append(f)
                if sample_files:
                    selected_sample = st.selectbox(
                        "Select a sample image:",
                        sample_files,
                        format_func=lambda x: f"{x.parent.name} - {x.name}",
                    )
                    uploaded_image = Image.open(selected_sample)
                else:
                    st.warning("No sample images found in dataset directory.")
            else:
                st.warning("Dataset directory not found.")

        predict_btn = st.button("🚀 Analyze Fingerprint & Predict", type="primary", use_container_width=True)

    with col_display:
        st.subheader("2. Preprocessing & Ridge Detail Inspection")
        is_valid_fp = False
        validation_msg = ""
        validation_metrics = {}
        if uploaded_image is not None:
            raw_np = np.array(uploaded_image)
            is_valid_fp, validation_msg, validation_metrics = validate_fingerprint_image(raw_np)
            gray = to_grayscale(raw_np)

            if not is_valid_fp:
                st.error(f"⚠️ **Not a Valid Fingerprint Scan** — {validation_msg}")
                st.image(uploaded_image, caption="Rejected Input Image", width=280)
                if validation_metrics:
                    with st.expander("View Fingerprint Validation Diagnostics"):
                        st.json(validation_metrics)
            else:
                resized = resize_image(gray, IMAGE_SIZE)
                clahe_img = apply_clahe(resized)

                p_col1, p_col2, p_col3 = st.columns(3)
                with p_col1:
                    st.image(uploaded_image, caption="1. Raw Input", width="stretch")
                with p_col2:
                    st.image(resized, caption="2. Grayscale & Resized (128x128)", width="stretch", clamp=True)
                with p_col3:
                    st.image(clahe_img, caption="3. CLAHE Enhanced Ridges", width="stretch", clamp=True)
                st.success(f"✅ {validation_msg}")
        else:
            st.info("Please upload an image or choose a sample to inspect preprocessing.")

    st.markdown("---")
    st.subheader("3. Model Prediction Results")

    if uploaded_image is not None and not is_valid_fp:
        st.warning("Prediction blocked: Please upload a valid monochrome fingerprint scan (or select a sample from the dataset).")
    elif uploaded_image is not None and predict_btn and is_valid_fp:
        with st.spinner("Processing image and running inference..."):
            try:
                # Load selected model
                if "CNN" in model_choice:
                    cnn_path = MODELS_DIR / f"cnn_{target_type}.pt"
                    if not cnn_path.exists():
                        st.warning(f"Trained CNN checkpoint not found at `{cnn_path}`. Run `python train_deep_learning.py --target {target_type}` first.")
                        st.stop()
                    model = CNNTrainer.load(cnn_path)
                    val_accs = model.history.get("val_acc", [])
                    if val_accs and max(val_accs) < 0.35:
                        st.warning(
                            f"⚠️ The saved `cnn_{target_type}.pt` checkpoint only reached "
                            f"{max(val_accs) * 100:.1f}% validation accuracy (under-trained). "
                            "Switch to **Random Forest (HOG + Texture)** in the sidebar for reliable predictions, "
                            "or retrain the CNN with more epochs on a GPU."
                        )
                    res = model.predict_single_image(raw_np)
                else:
                    rf_path = MODELS_DIR / f"baseline_random_forest_{target_type}.joblib"
                    if not rf_path.exists():
                        st.warning(f"Trained Random Forest checkpoint not found at `{rf_path}`. Run `python train_baseline.py --target {target_type}` first.")
                        st.stop()
                    model = BaselineClassifier.load(rf_path)
                    res = model.predict_single_image(raw_np)

                pred_class = res["predicted_class"]
                confidence = res["confidence"] * 100
                probabilities = res["probabilities"]

                res_col1, res_col2 = st.columns([1, 1.5])

                with res_col1:
                    st.markdown(f"""
                    <div class="prediction-card">
                        <div style="font-size: 1.1rem; color: #666; font-weight: 500;">PREDICTED BLOOD GROUP</div>
                        <div class="blood-badge">{pred_class}</div>
                        <div class="confidence-text">Estimated Confidence: {confidence:.2f}%</div>
                        <div style="font-size: 0.85rem; color: #888; margin-top: 10px;">
                            Model: {model_choice.split('(')[0].strip()}<br>
                            Mode: {target_type.upper()} Classification
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                with res_col2:
                    st.markdown("##### Prediction Probability Distribution")
                    prob_df = pd.DataFrame({
                        "Blood Group": list(probabilities.keys()),
                        "Probability (%)": [v * 100 for v in probabilities.values()]
                    }).sort_values(by="Probability (%)", ascending=False)

                    st.bar_chart(prob_df.set_index("Blood Group"), color="#b30000")
                    st.dataframe(prob_df.style.format({"Probability (%)": "{:.2f}%"}), width="stretch")

            except Exception as ex:
                st.error(f"Error during prediction: {ex}")


# ----------------------------------------------------------------------
# TAB 2: Dataset Explorer
# ----------------------------------------------------------------------
with tab_dataset:
    st.subheader("Dataset Overview & Cluster Exploration")
    st.markdown("""
    The dataset consists of **5,837 high-resolution fingerprint impressions** categorized into **8 blood group classes** (`A+`, `A-`, `B+`, `B-`, `AB+`, `AB-`, `O+`, `O-`).
    In this Kaggle dataset, file names follow cluster conventions `cluster_<cluster_id>_<sample_id>.BMP`.
    """)

    try:
        from src.dataset_loader import scan_dataset_directory
        df_data = scan_dataset_directory()

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.metric("Total Fingerprint Images", len(df_data))
            st.markdown("##### ABO (4-Class) Distribution")
            st.dataframe(df_data["class_abo"].value_counts().rename("Count"), width="stretch")

        with d_col2:
            st.metric("Number of Blood Group Classes", df_data["class_8"].nunique())
            st.markdown("##### 8-Class (ABO + Rh) Distribution")
            st.dataframe(df_data["class_8"].value_counts().rename("Count"), width="stretch")

        st.markdown("---")
        st.markdown("##### Dataset Sample Records")
        st.dataframe(df_data[["filename", "class_8", "class_abo", "cluster_id", "sample_id"]].head(20), width="stretch")

    except Exception as e:
        st.warning(f"Could not load dataset details: {e}")


# ----------------------------------------------------------------------
# TAB 3: Model Performance & Evaluation
# ----------------------------------------------------------------------
with tab_metrics:
    st.subheader("Model Evaluation & Experimental Results")
    st.markdown("""
    In accordance with the project SRS and research methodology, multiple models are evaluated against unseen test sets:
    - **Majority-Class Baseline (Dummy):** Reference benchmark.
    - **Random Forest Baseline:** Powered by Histogram of Oriented Gradients (HOG) and texture moments.
    - **FingerprintCNN:** Multi-layer Convolutional Neural Network with Batch Normalization, LeakyReLU, and Dropout.
    """)

    # Look for evaluation artifacts
    metrics_files = list(OUTPUTS_DIR.glob("*.csv"))
    if metrics_files:
        st.markdown("##### Comparative Benchmark Metrics")
        for mf in metrics_files:
            st.caption(f"Results from `{mf.name}`:")
            bench_df = pd.read_csv(mf)
            st.dataframe(bench_df, width="stretch")
    else:
        st.info("Run `python evaluate.py` to generate complete comparative benchmark tables.")

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown("##### Confusion Matrices")
        cm_plots = list(OUTPUTS_DIR.glob("confusion_matrix_*.png"))
        if cm_plots:
            for p in cm_plots:
                st.image(str(p), caption=p.stem, width="stretch")
        else:
            st.info("Train a model to view generated confusion matrices.")

    with m_col2:
        st.markdown("##### Learning Curves & Loss Plots")
        curve_plots = list(OUTPUTS_DIR.glob("*curves*.png"))
        if curve_plots:
            for p in curve_plots:
                st.image(str(p), caption=p.stem, width="stretch")
        else:
            st.info("Train FingerprintCNN to view loss and accuracy curves.")


# ----------------------------------------------------------------------
# TAB 4: Research Context & Literature References
# ----------------------------------------------------------------------
with tab_about:
    st.subheader("Project Objectives & Literature Foundation")
    st.markdown("""
    ### Research Questions
    - **RQ1:** Can a machine-learning or deep-learning model predict recorded ABO blood-group labels from fingerprint images with measurable classification performance?
    - **RQ2:** How reliably can model performance be evaluated on unseen participants, and what dataset limitations affect the interpretation of its results?

    ### Key Literature Review & Scientific Background
    1. **Rastogi et al. (2023):** Cross-sectional dermatoglyphic study of 800 subjects in Eastern India; observed a statistically significant association between primary ridge patterns and ABO blood groups ($p = 0.0003$), but not Rh factor.
    2. **Bhan et al. (2026):** Investigated 1,040 volunteers in Assam ($p = 0.030$), cautioning against pseudoreplication and emphasizing that statistical significance does not imply deterministic individual clinical prediction.
    3. **Chaudhary et al. (2017):** Studied 700 participants at Manipal Teaching Hospital and found **no** statistically significant association ($p > 0.05$), highlighting population variability and the necessity of empirical validation.
    4. **Sachan et al. (2026):** Evaluated deep learning architectures (LeNet, AlexNet, VGG, ResNet) on 6,000 fingerprint samples.
    5. **Kavati et al. (2026):** Deep Biometric Intelligence exploring CNNs and Vision Transformers for biometric blood group estimation.
    """)
