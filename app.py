import streamlit as st
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import pandas as pd

# -------------------------------
# Streamlit config
# -------------------------------
st.set_page_config(
    page_title="Auroral Morphology Classifier",
    layout="wide"
)

# -------------------------------
# Load models (cached)
# -------------------------------
@st.cache_resource
def load_models():
    conv_base = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    classifier = tf.keras.models.load_model(
        "vgg16_model_updated.keras"
    )
    conv_base.trainable = False
    classifier.trainable = False
    return conv_base, classifier

conv_base, classifier = load_models()

# -------------------------------
# Constants
# -------------------------------
class_names = [
    "Arc", "Cloudy", "Diffused",
    "Discrete", "Moon", "No_Aurora", "Twilight"
]

UPLOAD_DIR = "uploaded_images"
SAVE_DIR = "classified_images"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SAVE_DIR, exist_ok=True)

# Crop coordinates (ROI)
L, R, T, B = 90, 460, 0, 370

# -------------------------------
# Prediction function
# -------------------------------
def predict_image(img_path):
    # 1. Load and preprocess original image
    org_img = Image.open(img_path).convert("RGB")
    org_img = org_img.resize((550, 368))
    org_img = org_img.crop((L, T, R, B))

    # 2. Prepare for VGG16
    img = org_img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    # 3. Feature extraction + classification
    features = conv_base.predict(img_array, verbose=0)
    preds = classifier.predict(features, verbose=0)

    pred_idx = np.argmax(preds[0])
    predicted_class = class_names[pred_idx]
    confidence = float(np.max(preds[0]))

    # 4. Extract datetime from filename
    fname = os.path.basename(img_path)
    dt = None
    try:
        dt_str = fname.replace(".jpg", "").replace(".png", "")
        dt = datetime.strptime(dt_str, "%Y_%m_%d__%H_%M_%S")
    except:
        pass

    # 5. Annotate image
    draw = ImageDraw.Draw(org_img)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    draw.text(
        (10, 5),
        f"{predicted_class} ({confidence:.2f})",
        fill="yellow",
        font=font
    )

    if dt:
        draw.text(
            (10, org_img.height - 25),
            f"Maitri: {dt} UT",
            fill="yellow",
            font=font
        )

    # 6. Save labeled image
    save_path = os.path.join(SAVE_DIR, fname)
    org_img.save(save_path)

    return fname, predicted_class, confidence, save_path

# -------------------------------
# Folder classification
# -------------------------------
def classify_images(image_paths):
    results = []

    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(predict_image, path)
            for path in image_paths
        ]

        for future in as_completed(futures):
            fname, cls, conf, save_path = future.result()
            results.append({
                "filename": fname,
                "predicted_class": cls,
                "confidence": conf,
                "labeled_image_path": save_path
            })

    return pd.DataFrame(results)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("Auroral Morphological Classification")
st.write(
    "Upload all-sky camera images for automatic auroral morphology identification."
)

uploaded_files = st.file_uploader(
    "Upload images",
    type=["jpg", "png"],
    accept_multiple_files=True
)

if uploaded_files:
    image_paths = []

    for file in uploaded_files:
        save_path = os.path.join(UPLOAD_DIR, file.name)
        with open(save_path, "wb") as f:
            f.write(file.getbuffer())
        image_paths.append(save_path)

    with st.spinner("Classifying images..."):
        df = classify_images(image_paths)

    st.success("Classification completed")

    # Display table
    st.subheader("Results")
    st.dataframe(df, use_container_width=True)

    # Download CSV
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV",
        data=csv,
        file_name="aurora_classification_results.csv",
        mime="text/csv"
    )

    # Show labeled images
    st.subheader("Labeled Images")
    cols = st.columns(3)
    for idx, path in enumerate(df["labeled_image_path"]):
        with cols[idx % 3]:
            st.image(path, use_container_width=True)
