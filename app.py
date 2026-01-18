import streamlit as st
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensorflow.keras.models import load_model
from keras.applications.vgg16 import VGG16
from keras.preprocessing import image
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import pandas as pd

# ===============================
# Streamlit page config
# ===============================
st.set_page_config(
    page_title="Auroral Morphological Classification",
    layout="wide"
)

# ===============================
# Load models (cached for cloud)
# ===============================
@st.cache_resource
def load_models():
    conv = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    clf = load_model("vgg16_model_updated.keras")
    clf.trainable = False
    return conv, clf

conv_base, classifier = load_models()

# ===============================
# Global settings
# ===============================
class_names = [
    "Arc", "Cloudy", "Diffused", "Discrete",
    "Moon", "No_Aurora", "Twilight"
]

SAVE_DIR = "classified_images"
UPLOAD_DIR = "uploaded_images"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ROI crop (based on your ASC geometry)
L, R, T, B = 90, 460, 0, 370

# ===============================
# Prediction function
# ===============================
def prediction(img_path):

    # --- Load & preprocess ---
    org_img = Image.open(img_path).convert("RGB")
    org_img = org_img.resize((550, 368))
    org_img = org_img.crop((L, T, R, B))

    img = org_img.resize((224, 224))
    img_tensor = image.img_to_array(img) / 255.0
    img_tensor = np.expand_dims(img_tensor, axis=0)

    # --- Model inference ---
    features = conv_base.predict(img_tensor, verbose=0)
    pred = classifier.predict(features, verbose=0)

    pred_idx = np.argmax(pred[0])
    predicted_class = class_names[pred_idx]
    confidence = float(np.max(pred[0]))

    # --- Extract datetime from filename ---
    fname = os.path.basename(img_path)
    dt = None
    try:
        datetime_str = fname.replace(".jpg", "").replace(".png", "")
        dt = datetime.strptime(datetime_str, "%Y_%m_%d__%H_%M_%S")
    except:
        pass

    # --- Annotate image ---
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
            (10, org_img.height - 20),
            f"Maitri : {dt} UT",
            fill="yellow",
            font=font
        )

    # --- Save output ---
    save_path = os.path.join(SAVE_DIR, fname)
    org_img.save(save_path)

    return fname, predicted_class, confidence, save_path


# ===============================
# Folder classification
# ===============================
def classify_images(image_paths):

    results = []

    with ThreadPoolExecutor() as executor:
        futures = [executor.submit(prediction, p) for p in image_paths]

        for future in as_completed(futures):
            fname, cls, conf, out_path = future.result()
            results.append({
                "Filename": fname,
                "Predicted_Class": cls,
                "Confidence": conf,
                "Annotated_Image": out_path
            })

    return pd.DataFrame(results)


# ===============================
# Streamlit UI
# ===============================
st.title("🌌 Auroral Morphological Classification")
st.markdown(
    """
    Upload **All-Sky Camera (ASC)** auroral images.  
    Recommended resolutions: **5496×3672 or 2748×1836**
    """
)

uploaded_files = st.file_uploader(
    "Upload auroral images",
    type=["jpg", "png"],
    accept_multiple_files=True
)

if uploaded_files:

    image_paths = []

    for file in uploaded_files:
        path = os.path.join(UPLOAD_DIR, file.name)
        with open(path, "wb") as f:
            f.write(file.getbuffer())
        image_paths.append(path)

    with st.spinner("Classifying auroral morphology..."):
        df = classify_images(image_paths)

    st.success("Classification completed")

    # --- Results table ---
    st.subheader("📊 Classification Results")
    st.dataframe(df)

    # --- Download CSV ---
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download Results CSV",
        csv,
        "aurora_classification_results.csv",
        "text/csv"
    )

    # --- Display images ---
    st.subheader("🖼 Labeled Images")
    cols = st.columns(3)
    for idx, row in df.iterrows():
        with cols[idx % 3]:
            st.image(row["Annotated_Image"], caption=row["Predicted_Class"], use_column_width=True)

else:
    st.info("Please upload auroral images to begin.")
