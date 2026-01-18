import streamlit as st
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import VGG16
from tensorflow.keras.preprocessing import image

# ----------------------------------
# TensorFlow safety (CPU only)
# ----------------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# ----------------------------------
# App configuration
# ----------------------------------
st.set_page_config(
    page_title="Auroral Morphological Classification",
    layout="wide"
)

st.title("🌌 Auroral Morphological Classification")
st.write(
    "Upload all-sky camera images to classify auroral morphology "
    "(Arc, Diffuse, Discrete, etc.)."
)

# ----------------------------------
# Load models (cached)
# ----------------------------------
@st.cache_resource
def load_models():
    conv_base = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    conv_base.trainable = False

    classifier = load_model("vgg16_model_updated.keras")
    classifier.trainable = False

    return conv_base, classifier


conv_base, classifier = load_models()

# ----------------------------------
# Class labels
# ----------------------------------
class_names = [
    "Arc",
    "Cloudy",
    "Diffused",
    "Discrete",
    "Moon",
    "No_Aurora",
    "Twilight"
]

# ----------------------------------
# Directories
# ----------------------------------
UPLOAD_DIR = "uploaded_images"
OUTPUT_DIR = "classified_images"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------
# ROI crop (camera dependent)
# ----------------------------------
L, R, T, B = 90, 460, 0, 370

# ----------------------------------
# Prediction function
# ----------------------------------
def predict_image(img_path):
    # Load and preprocess image
    org_img = Image.open(img_path).convert("RGB")
    org_img = org_img.resize((550, 368))
    roi_img = org_img.crop((L, T, R, B))

    img = roi_img.resize((224, 224))
    img_arr = image.img_to_array(img) / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)

    # Feature extraction + classification
    features = conv_base.predict(img_arr, verbose=0)
    preds = classifier.predict(features, verbose=0)

    idx = np.argmax(preds[0])
    label = class_names[idx]
    confidence = float(np.max(preds[0]))

    # Parse datetime from filename
    fname = os.path.basename(img_path)
    try:
        dt_str = fname.replace("cropped_resized_", "").replace(".jpg", "")
        dt = datetime.strptime(dt_str, "%Y_%m_%d__%H_%M_%S")
    except Exception:
        dt = None

    # Annotate image
    draw = ImageDraw.Draw(roi_img)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    draw.text(
        (10, 5),
        f"{label} ({confidence:.2f})",
        fill="yellow",
        font=font
    )

    if dt:
        draw.text(
            (10, roi_img.height - 25),
            f"Maitri: {dt} UT",
            fill="yellow",
            font=font
        )

    # Save output
    save_path = os.path.join(OUTPUT_DIR, fname)
    roi_img.save(save_path)

    return {
        "filename": fname,
        "predicted_class": label,
        "confidence": confidence,
        "labeled_image_path": save_path
    }

# ----------------------------------
# Batch processing
# ----------------------------------
def classify_folder(folder_path):
    results = []

    images = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.lower().endswith((".jpg", ".png"))
    ]

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(predict_image, img) for img in images]

        for future in as_completed(futures):
            results.append(future.result())

    return pd.DataFrame(results)

# ----------------------------------
# Streamlit UI
# ----------------------------------
uploaded_files = st.file_uploader(
    "📤 Upload auroral images",
    type=["jpg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    # Save uploaded files
    for f in uploaded_files:
        save_path = os.path.join(UPLOAD_DIR, f.name)
        with open(save_path, "wb") as fp:
            fp.write(f.getbuffer())

    st.success(f"{len(uploaded_files)} images uploaded successfully.")

    # Run classification
    with st.spinner("Classifying images..."):
        df = classify_folder(UPLOAD_DIR)

    st.subheader("📊 Classification Results")
    st.dataframe(df, use_container_width=True)

    # CSV download
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download CSV Results",
        data=csv,
        file_name="aurora_classification_results.csv",
        mime="text/csv"
    )

    # Show labeled images
    st.subheader("🖼️ Labeled Images")
    cols = st.columns(3)
    for idx, row in df.iterrows():
        with cols[idx % 3]:
            st.image(row["labeled_image_path"], caption=row["predicted_class"])
