import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import json

from PIL import Image
from pathlib import Path
import plotly.express as px


# ---------------- PROJECT PATHS ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "leaflens_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
RESULTS_PATH = BASE_DIR / "results"


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="LeafLens",
    page_icon="🌸",
    layout="wide"
)


# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    text-align: center;
}

.metric-title {
    color: #64748b;
    font-size: 15px;
}

.metric-value {
    color: #15803d;
    font-size: 30px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as file:
        return json.load(file)


# ---------------- SIDEBAR ----------------

st.sidebar.title("🌸 LeafLens")

st.sidebar.write("Flower Classification System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dashboard",
        "Dataset Analysis",
        "Model Performance",
        "Lighting Analysis",
        "Flower Prediction",
        "About Project"
    ]
)


# ---------------- HOME ----------------

if page == "Home":

    st.title("🌸 LeafLens")
    st.subheader("Flower Classification Under Changing Light")

    st.write("""
    LeafLens is a machine learning-based flower classification
    system that identifies four flower categories using
    image processing and deep learning.
    """)

    st.markdown("---")

    st.subheader("Our Flower Categories")

    col1, col2, col3, col4 = st.columns(4)

    flowers = [
        ("🌼", "Frangipani"),
        ("🌺", "Hibiscus"),
        ("🌻", "Marigold"),
        ("🌹", "Rose")
    ]

    for col, flower in zip(
        [col1, col2, col3, col4], flowers
    ):
        with col:
            st.markdown(f"### {flower[0]}")
            st.write(flower[1])

    st.markdown("---")

    st.info(
        "Use the sidebar to explore dataset analysis, "
        "model performance, lighting analysis and flower prediction."
    )


# ---------------- DASHBOARD ----------------

elif page == "Dashboard":

    st.title("📊 Project Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("Total Images", "1080"),
        ("Flower Classes", "4"),
        ("Model Accuracy", "94.51%"),
        ("Correct Predictions", "155 / 164")
    ]

    for col, metric in zip(
        [col1, col2, col3, col4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{metric[0]}</div>
                <div class="metric-value">{metric[1]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Dataset Distribution")

    data = pd.DataFrame({
        "Flower": [
            "Frangipani",
            "Hibiscus",
            "Marigold",
            "Rose"
        ],
        "Images": [270, 270, 270, 270]
    })

    fig = px.bar(
        data,
        x="Flower",
        y="Images",
        color="Flower",
        title="Images per Flower Category"
    )

    st.plotly_chart(fig, use_container_width=True)


# ---------------- DATASET ANALYSIS ----------------

elif page == "Dataset Analysis":

    st.title("📁 Dataset Analysis")

    st.write("Total Dataset Images: **1080**")

    data = pd.DataFrame({
        "Flower Category": [
            "Frangipani",
            "Hibiscus",
            "Marigold",
            "Rose"
        ],
        "Total Images": [270, 270, 270, 270],
        "Training": [189, 189, 189, 190],
        "Validation": [40, 40, 40, 39],
        "Testing": [41, 41, 41, 41]
    })

    st.dataframe(data, use_container_width=True)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Images", "757")
    col2.metric("Validation Images", "159")
    col3.metric("Testing Images", "164")

    st.subheader("Dataset Verification")

    st.success("Valid Images: 1080")
    st.success("Corrupted Images: 0")
    st.success("Exact Duplicate Images: 0")


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    st.title("🤖 Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Training Accuracy", "99.87%")
    col2.metric("Validation Accuracy", "94.97%")
    col3.metric("Testing Accuracy", "94.51%")

    st.markdown("---")

    st.subheader("Classification Report")

    report = pd.DataFrame({
        "Flower": [
            "Frangipani",
            "Hibiscus",
            "Marigold",
            "Rose"
        ],
        "Precision": [1.00, 0.97, 0.95, 0.87],
        "Recall": [0.85, 0.93, 1.00, 1.00],
        "F1 Score": [0.92, 0.95, 0.98, 0.93]
    })

    st.dataframe(
        report.style.format({
            "Precision": "{:.2f}",
            "Recall": "{:.2f}",
            "F1 Score": "{:.2f}"
        }),
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Confusion Matrix")

    matrix_path = RESULTS_PATH / "confusion_matrix.png"

    if matrix_path.exists():
        st.image(
            str(matrix_path),
            caption="Model Confusion Matrix",
            use_container_width=True
        )
    else:
        st.warning("Confusion matrix image not found.")


# ---------------- LIGHTING ANALYSIS ----------------

elif page == "Lighting Analysis":

    st.title("💡 Lighting Analysis")

    st.write(
        "Model accuracy under different simulated lighting conditions."
    )

    lighting_data = pd.DataFrame({
        "Lighting Condition": [
            "Normal Lighting",
            "Low Lighting",
            "Bright Lighting"
        ],
        "Accuracy": [94.51, 69.51, 35.98]
    })

    fig = px.bar(
        lighting_data,
        x="Lighting Condition",
        y="Accuracy",
        color="Lighting Condition",
        text="Accuracy",
        title="Accuracy Under Different Lighting Conditions"
    )

    fig.update_layout(
        yaxis_title="Accuracy (%)",
        yaxis_range=[0, 100]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        lighting_data,
        use_container_width=True
    )

    st.warning(
        "These results are from simulated lighting adjustments, "
        "not independent real-world lighting photographs."
    )


# ---------------- FLOWER PREDICTION ----------------

elif page == "Flower Prediction":

    st.title("🌸 Flower Prediction")

    st.write("Upload a flower image to identify its category.")

    uploaded_file = st.file_uploader(
        "Choose a Flower Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Flower Image",
            width=350
        )

        if st.button("Predict Flower"):

            with st.spinner("Analyzing image..."):

                model = load_model()
                class_names = load_classes()

                resized_image = image.resize((224, 224))

                image_array = np.array(
                    resized_image
                ) / 255.0

                image_array = np.expand_dims(
                    image_array, axis=0
                )

                prediction = model.predict(
                    image_array,
                    verbose=0
                )

                predicted_index = np.argmax(
                    prediction[0]
                )

                predicted_flower = class_names[
                    predicted_index
                ]

                confidence = (
                    float(prediction[0][predicted_index]) * 100
                )

            st.success(
                f"Predicted Flower: {predicted_flower}"
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    st.title("ℹ️ About LeafLens")

    st.write("""
    LeafLens is a machine learning mini project designed
    to classify flower images into four categories.

    **Project Objectives**
    - Flower image classification.
    - Image preprocessing.
    - Deep learning model training.
    - Model performance evaluation.
    - Testing under changing lighting conditions.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - TensorFlow
    - Streamlit
    - NumPy
    - Pandas
    - OpenCV
    - Matplotlib
    - Plotly
    """)

    st.subheader("Model Information")

    st.write("Model Type: Convolutional Neural Network (CNN)")
    st.write("Input Image Size: 224 × 224")
    st.write("Number of Classes: 4")