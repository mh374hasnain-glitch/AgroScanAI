
import json
from pathlib import Path
from datetime import datetime

import numpy as np
import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from io import BytesIO
from PIL import Image
import csv
from io import StringIO


# ==================================================
# 1. PROJECT PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "crop_disease_model.keras"
CLASS_NAMES_PATH = ROOT / "models" / "class_names.json"
HISTORY_PATH = ROOT / "history" / "predictions.json"

IMG_SIZE = (224, 224)


# ==================================================
# 2. PAGE SETTINGS
# ==================================================

st.set_page_config(
    page_title="AgroScan AI",
    page_icon="🌱",
    layout="wide"
)


# ==================================================
# 3. PROFESSIONAL DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background-color: #f5f9f5;
}


[data-testid="stSidebar"] {
    background-color: #dff0e2 !important;
}

[data-testid="stSidebar"] * {
    color: #14532d !important;
    font-weight: 600;
}

[data-testid="stSidebar"] label {
    color: #14532d !important;
}



[data-testid="stSidebar"] label {
    color: #1b5e20 !important;
    font-weight: 600 !important;
}

[data-testid="stSidebar"] input {
    color: #1b5e20 !important;
}

.hero {
    background: linear-gradient(120deg, #176b3a, #39a96b);
    padding: 28px;
    border-radius: 16px;
    color: white;
    margin-bottom: 20px;
}

.hero h1 {
    color: white;
    font-size: 32px;
}

.hero p {
    color: #eaffed;
    font-size: 16px;
}


div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #ffffff, #e8f5e9);
    border: 1px solid #b7dfbd;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 4px 12px rgba(30, 100, 50, 0.10);
    transition: transform 0.2s ease;
}

div[data-testid="stMetricLabel"] {
    color: #276738 !important;
    font-size: 16px !important;
    font-weight: 700 !important;
}

div[data-testid="stMetricValue"] {
    color: #14532d !important;
    font-size: 30px !important;
    font-weight: 800 !important;
}

/* Text Visibility Fix */

[data-testid="stAppViewContainer"] {
    color: #1f2937 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
    color: #14532d !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] label {
    color: #374151 !important;
}

[data-testid="stMetricLabel"] {
    color: #374151 !important;
}

[data-testid="stMetricValue"] {
    color: #14532d !important;
}
/* Information Boxes Color Fix */

[data-testid="stAlert"] {
    background-color: #e8f5e9 !important;
    border: 1px solid #a5d6a7 !important;
    border-radius: 10px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] strong {
    color: #14532d !important;
}
/* Force Light Green Info Boxes */

div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
.stAlert {
    background-color: #e8f5e9 !important;
    color: #14532d !important;
    border: 1px solid #a5d6a7 !important;
}

div[data-testid="stAlert"] * {
    color: #14532d !important;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    font-size: 18px !important;
    font-weight: 700 !important;
    color: #14532d !important;
}
/* Dashboard headings */
h1 {
    font-size: 38px !important;
    font-weight: 800 !important;
}

h2 {
    font-size: 30px !important;
}

h3 {
    font-size: 25px !important;
}

/* Dashboard normal text */
.stMarkdown p {
    font-size: 18px !important;
}

/* Dashboard information boxes */
.stAlert p {
    font-size: 17px !important;
}
div[data-testid="stMetricValue"] {
    font-size: 38px !important;
    font-weight: 900 !important;
    color: #14532d !important;
}
.hero {
    background: linear-gradient(135deg, #14532d, #4caf50);
    padding: 35px 25px;
    border-radius: 18px;
    text-align: center;
    color: white !important;
    margin-bottom: 25px;
    box-shadow: 0 5px 15px rgba(0, 80, 30, 0.2);
}

.hero h1 {
    color: white !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

.hero p {
    color: white !important;
    font-size: 19px !important;
}
div[data-testid="stAlert"] {
    background: linear-gradient(135deg, #ffffff, #e8f5e9) !important;
    border: 1px solid #b7dfbd !important;
    border-radius: 15px !important;
    padding: 18px !important;
    box-shadow: 0 4px 10px rgba(30, 100, 50, 0.08);
}

div[data-testid="stAlert"] p {
    color: #14532d !important;
    font-size: 17px !important;
    font-weight: 500 !important;
div[data-testid="stDownloadButton"] button {
    width: 100% !important;
    min-height: 70px !important;
    background: linear-gradient(135deg, #166534, #22a447) !important;
    color: white !important;
    font-size: 22px !important;
    font-weight: 800 !important;
    padding: 20px 25px !important;
    border: none !important;
    border-radius: 14px !important;
    box-shadow: 0 5px 15px rgba(30, 100, 50, 0.25);
}

div[data-testid="stDownloadButton"] button:hover {
    background: #14532d !important;
    color: white !important;
}
}
</style>
""", unsafe_allow_html=True)



# ==================================================
# 4. CROP INFORMATION
# ==================================================

crop_data = {
    "Tomato": {
        "description": "Tomato is an important vegetable crop.",
        "season": "Spring and summer",
        "sunlight": "6-8 hours daily",
        "water": "Regular watering",
        "soil": "Well-drained fertile soil",
        "diseases": ["Early Blight", "Late Blight", "Bacterial Spot", "Healthy"],
        "tips": [
            "Provide sufficient sunlight.",
            "Avoid overwatering.",
            "Monitor leaves regularly.",
            "Maintain proper spacing."
        ]
    },

    "Potato": {
        "description": "Potato is a widely grown food crop.",
        "season": "Cool season",
        "sunlight": "6-8 hours daily",
        "water": "Moderate watering",
        "soil": "Loose and well-drained soil",
        "diseases": ["Early Blight", "Late Blight", "Healthy"],
        "tips": [
            "Use healthy seed potatoes.",
            "Avoid waterlogging.",
            "Keep soil loose.",
            "Check leaves for disease."
        ]
    },

    "Pepper": {
        "description": "Pepper is a vegetable crop used in many dishes.",
        "season": "Warm season",
        "sunlight": "6-8 hours daily",
        "water": "Regular moderate watering",
        "soil": "Fertile well-drained soil",
        "diseases": ["Bacterial Spot", "Healthy"],
        "tips": [
            "Provide enough sunlight.",
            "Avoid excessive watering.",
            "Keep plants properly spaced.",
            "Remove badly infected leaves."
        ]
    },

    "Apple": {
        "description": "Apple is an important fruit crop.",
        "season": "Varies by variety and location",
        "sunlight": "Full sunlight",
        "water": "Deep and regular watering",
        "soil": "Well-drained loamy soil",
        "diseases": ["Apple Scab", "Black Rot", "Healthy"],
        "tips": [
            "Prune trees carefully.",
            "Remove fallen infected leaves.",
            "Maintain good air circulation.",
            "Monitor fruits and leaves."
        ]
    },

    "Corn": {
        "description": "Corn is an important cereal crop.",
        "season": "Warm growing season",
        "sunlight": "Full sunlight",
        "water": "Regular watering",
        "soil": "Fertile well-drained soil",
        "diseases": ["Common Rust", "Northern Leaf Blight", "Healthy"],
        "tips": [
            "Plant in suitable conditions.",
            "Keep weeds under control.",
            "Provide water during dry periods.",
            "Inspect leaves regularly."
        ]
    },

    "Grape": {
        "description": "Grapes are grown for fresh fruit and other products.",
        "season": "Varies by variety",
        "sunlight": "Full sunlight",
        "water": "Moderate watering",
        "soil": "Well-drained soil",
        "diseases": ["Black Rot", "Esca", "Healthy"],
        "tips": [
            "Prune vines properly.",
            "Avoid excessive leaf moisture.",
            "Remove infected plant material.",
            "Maintain good air circulation."
        ]
    }
}


# ==================================================
# 5. DISEASE TREATMENT
# ==================================================

treatment_data = {
    "Early Blight": {
        "description": "A fungal disease that can cause dark spots on leaves.",
        "symptoms": [
            "Dark circular spots",
            "Yellowing leaves",
            "Premature leaf fall"
        ],
        "treatment": [
            "Remove badly infected leaves.",
            "Avoid watering directly on leaves.",
            "Improve air circulation.",
            "Ask a local agriculture expert about suitable fungicides."
        ]
    },

    "Late Blight": {
        "description": "A serious disease that can affect leaves and fruits.",
        "symptoms": [
            "Dark water-soaked patches",
            "Brown leaf areas",
            "Rapid plant damage in favorable conditions"
        ],
        "treatment": [
            "Remove infected plant material.",
            "Avoid overhead irrigation.",
            "Keep plants properly spaced.",
            "Consult a local agriculture expert."
        ]
    },

    "Bacterial Spot": {
        "description": "A bacterial disease that causes spots on leaves and fruits.",
        "symptoms": [
            "Small dark spots",
            "Yellow areas around spots",
            "Leaf damage"
        ],
        "treatment": [
            "Avoid handling wet plants.",
            "Remove severely infected leaves.",
            "Use clean tools.",
            "Seek locally approved disease-management advice."
        ]
    },

    "Apple Scab": {
        "description": "A fungal disease that affects apple leaves and fruits.",
        "symptoms": [
            "Olive-colored leaf spots",
            "Dark fruit lesions",
            "Leaf drop"
        ],
        "treatment": [
            "Remove fallen infected leaves.",
            "Prune to improve air circulation.",
            "Monitor trees during wet weather.",
            "Ask an agricultural expert about local control options."
        ]
    },

    "Black Rot": {
        "description": "A fungal disease that can affect different crops.",
        "symptoms": [
            "Dark lesions",
            "Dead plant tissue",
            "Fruit or leaf damage"
        ],
        "treatment": [
            "Remove infected plant material.",
            "Keep the growing area clean.",
            "Avoid unnecessary leaf wetness.",
            "Get crop-specific advice before using chemicals."
        ]
    },

    "Common Rust": {
        "description": "A fungal disease associated with rust-colored pustules.",
        "symptoms": [
            "Orange or brown pustules",
            "Leaf discoloration",
            "Reduced leaf health"
        ],
        "treatment": [
            "Monitor the crop regularly.",
            "Remove heavily infected debris.",
            "Use suitable resistant varieties where available.",
            "Consult a local agriculture expert."
        ]
    },

    "Northern Leaf Blight": {
        "description": "A fungal disease that can cause long lesions on corn leaves.",
        "symptoms": [
            "Long gray-green lesions",
            "Brown leaf areas",
            "Reduced plant health"
        ],
        "treatment": [
            "Use healthy seed.",
            "Remove infected crop residue where appropriate.",
            "Maintain crop rotation.",
            "Ask an expert about locally suitable management."
        ]
    },

    "Esca": {
        "description": "A grapevine trunk disease complex.",
        "symptoms": [
            "Leaf discoloration",
            "Dead branches",
            "Declining vine health"
        ],
        "treatment": [
            "Prune carefully in dry weather.",
            "Remove severely affected plant material.",
            "Disinfect pruning tools.",
            "Seek advice from a grape-production specialist."
        ]
    }
}


# ==================================================
# 6. FERTILIZER GUIDANCE
# ==================================================

fertilizer_data = {
    "Tomato": {
        "recommendation": "Tomatoes generally need balanced nutrition.",
        "tips": [
            "Use soil-test results to guide fertilizer selection.",
            "Avoid excessive nitrogen.",
            "Maintain adequate potassium and phosphorus.",
            "Add suitable organic matter when needed."
        ]
    },

    "Potato": {
        "recommendation": "Potatoes need balanced nutrients for healthy growth.",
        "tips": [
            "Test soil before fertilizer application.",
            "Use suitable nitrogen, phosphorus and potassium sources.",
            "Avoid excessive fertilizer.",
            "Follow local agriculture recommendations."
        ]
    },

    "Pepper": {
        "recommendation": "Pepper plants benefit from balanced nutrition.",
        "tips": [
            "Use well-decomposed organic matter.",
            "Avoid excessive nitrogen.",
            "Check soil nutrient levels.",
            "Apply fertilizer according to crop stage."
        ]
    },

    "Apple": {
        "recommendation": "Apple trees need nutrition based on soil and tree condition.",
        "tips": [
            "Use soil and leaf testing where available.",
            "Apply organic matter when suitable.",
            "Avoid excessive nitrogen.",
            "Follow local orchard recommendations."
        ]
    },

    "Corn": {
        "recommendation": "Corn requires balanced nutrition for healthy growth.",
        "tips": [
            "Check soil fertility before planting.",
            "Plan nitrogen application according to crop stage.",
            "Avoid applying fertilizer near plant stems.",
            "Follow local agriculture guidance."
        ]
    },

    "Grape": {
        "recommendation": "Grapevines need balanced nutrition.",
        "tips": [
            "Use soil testing to identify nutrient needs.",
            "Avoid excessive nitrogen.",
            "Maintain suitable organic matter.",
            "Follow local vineyard recommendations."
        ]
    }
}


# ==================================================
# 7. HELPER FUNCTIONS
# ==================================================

def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)

    if isinstance(names, dict):
        try:
            names = [names[str(i)] for i in range(len(names))]
        except KeyError:
            names = list(names.values())

    return names


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"AI model not found: {MODEL_PATH}"
        )

    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow could not load. Windows Application Control may be blocking "
            "its DLL files, or the virtual environment may need TensorFlow reinstalled."
        ) from error

    return tf.keras.models.load_model(MODEL_PATH)


def load_history():
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not HISTORY_PATH.exists():
        return []

    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_history(history):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


def prepare_image(image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)

    return np.expand_dims(image_array, axis=0)


def get_crop_name(class_name):
    crop = class_name.split("___")[0].replace("_", " ")

    crop_mapping = {
        "Pepper bell": "Pepper",
        "Pepper": "Pepper",
        "Tomato": "Tomato",
        "Potato": "Potato",
        "Apple": "Apple",
        "Corn": "Corn",
        "Grape": "Grape"
    }

    return crop_mapping.get(crop, crop)


def get_disease_name(class_name):
    if "___" not in class_name:
        return class_name

    disease = class_name.split("___", 1)[1]
    return disease.replace("_", " ")


def get_prediction(model, image, class_names):
    image_array = prepare_image(image)

    predictions = model.predict(image_array, verbose=0)[0]
    predictions = np.asarray(predictions, dtype=np.float64)

    if predictions.ndim != 1:
        raise ValueError("Unexpected model prediction format.")

    if len(predictions) != len(class_names):
        raise ValueError(
            "Model output count does not match class_names.json."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Model returned invalid prediction values.")

    if (
        np.any(predictions < 0)
        or np.any(predictions > 1)
        or not np.isclose(np.sum(predictions), 1.0, atol=0.02)
    ):
        shifted = predictions - np.max(predictions)
        exponentials = np.exp(shifted)
        predictions = exponentials / np.sum(exponentials)

    top_indices = np.argsort(predictions)[::-1][:3]

    results = []

    for index in top_indices:
        results.append({
            "class": str(class_names[index]),
            "confidence": float(predictions[index]) * 100
        })

    return results


def show_bullet_list(items):
    for item in items:
        st.write("• " + item)


def show_crop_information(crop_name):
    info = crop_data[crop_name]

    st.subheader("🌿 Crop Description")
    st.write(info["description"])

    col1, col2 = st.columns(2)

    with col1:
        st.info("🌱 Season: " + info["season"])
        st.info("☀️ Sunlight: " + info["sunlight"])

    with col2:
        st.info("💧 Water: " + info["water"])
        st.info("🌍 Soil: " + info["soil"])

    st.subheader("🦠 Common Conditions")
    show_bullet_list(info["diseases"])

    st.subheader("🌿 Growing Tips")
    show_bullet_list(info["tips"])


# ==================================================
# 8. LOAD MODEL AND HISTORY
# ==================================================

history = load_history()

try:
    class_names = load_class_names()
    model = load_model()
    model_ready = True
    model_error = None

except Exception as error:
    class_names = []
    model = None
    model_ready = False
    model_error = str(error)


# ==================================================
# 9. SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#176b3a;'>🌱 AgroScan AI</h2>",
        unsafe_allow_html=True
    )

    st.caption("Smart Agriculture Assistant")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Analyze Leaf",
            "Crop Information",
            "Disease Treatment",
            "Fertilizer Recommendation",
            "Irrigation Management",
            "Weather Guidance",
            "Prediction History",
            "About Project"
        ]
    )

    st.divider()

    if model_ready:
        st.success("AI Model Loaded")
    else:
        st.error("AI Model Not Ready")
        st.caption(model_error)


# ==================================================
# 10. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🌱 Welcome to AgroScan AI</h1>
        <p>Smart Crop Disease Detection and Agriculture Guidance</p>
    </div>
    """, unsafe_allow_html=True)

    total_predictions = len(history)

    healthy_count = sum(
        1 for item in history
        if "healthy" in item.get("disease", "").lower()
    )

    disease_count = total_predictions - healthy_count

    col1, col2, col3 = st.columns(3)

    col1.metric("📊 Total Predictions", total_predictions)
    col2.metric("🌿 Healthy Results", healthy_count)
    col3.metric("🦠 Disease Results", disease_count)

    st.subheader("🎯 AI Performance Summary")

    if total_predictions > 0:
        healthy_percentage = (healthy_count / total_predictions) * 100
        disease_percentage = (disease_count / total_predictions) * 100

        col1, col2 = st.columns(2)

        with col1:
            st.success(f"🌿 Healthy Rate: {healthy_percentage:.2f}%")

        with col2:
            st.error(f"🦠 Disease Rate: {disease_percentage:.2f}%")
    else:
        st.info("Make your first prediction to see AI performance.")


    st.divider()

    st.subheader("🚀 Explore AgroScan AI")

    col1, col2 = st.columns(2)

    with col1:
        st.info(
            "**AI Disease Detection**\n\n"
            "Upload a crop leaf image to get an AI prediction."
        )

        st.info(
            "**Crop Information**\n\n"
            "Learn about crops, growing conditions and tips."
        )

    with col2:
        st.info(
            "**Treatment Guidance**\n\n"
            "Explore information about common crop diseases."
        )

        st.info(
            "**Smart Agriculture**\n\n"
            "Explore fertilizer, irrigation and weather guidance."
        )

    st.divider()

    st.subheader("📈 Prediction Overview")

    if history:

        chart_data = {
            "Result": ["Healthy", "Disease"],
            "Count": [healthy_count, disease_count]
        }

        st.bar_chart(
            chart_data,
            x="Result",
            y="Count"
        )
        st.subheader("🌾 Crop-wise Disease Statistics")

        crop_disease_data = {}

        for item in history:
            crop = item.get("crop", "").strip()
            disease = item.get("disease", "Unknown")

            if crop and crop.lower() != "unknown" and "healthy" not in disease.lower():
                crop_disease_data[crop] = crop_disease_data.get(crop, 0) + 1

        if crop_disease_data:
            crop_chart = {
                "Crop": list(crop_disease_data.keys()),
                "Disease Cases": list(crop_disease_data.values())
            }

            st.bar_chart(
                crop_chart,
                x="Crop",
                y="Disease Cases"
            )
        else:
            st.info("No crop disease records available.")

        st.subheader("🕒 Recent Predictions")

        for item in reversed(history[-5:]):
            crop = item.get("crop", "Unknown")
            disease = item.get("disease", "Unknown")
            confidence = item.get("confidence", 0)
            date = item.get("date", "Date not available")

            with st.container(border=True):
                st.markdown(f"### 🌿 {crop}")
                st.write(f"**Disease:** {disease}")
                st.write(f"**Confidence:** {confidence:.2f}%")
                st.caption(f"📅 Date: {date}")




# ==================================================
# 11. AI DISEASE DETECTION
# ==================================================

elif page == "Analyze Leaf":

    st.markdown("""
<div class="hero">
    <h1>🔬 Analyze Crop Leaf</h1>
    <p>Upload a leaf image and detect crop diseases using AI</p>
</div>
""", unsafe_allow_html=True)

    st.write(
        "Upload a clear crop leaf image to analyze its condition."
    )

    if not model_ready:
        st.error(
            "AI model could not be loaded. Check the model and "
            "class_names.json files."
        )

    else:

        st.subheader("📸 Upload Crop Leaf Image")

st.write(
    "Upload a clear image of a crop leaf "
    "to detect possible diseases using AI."
)

uploaded_file = st.file_uploader(
    "Choose a Leaf Image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG"
)
if uploaded_file is not None:

            image = Image.open(uploaded_file)

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    image,
                    caption="🌿 Uploaded Crop Leaf Image",
                    use_container_width=True
                )

                st.caption(
                    "Image successfully uploaded. Ready for AI analysis."
                )

            with col2:
                st.subheader("🌱 Image Analysis")

                if st.button("🔍 Analyze Image", type="primary"):

                    try:
                        with st.spinner("Analyzing crop image..."):

                            results = get_prediction(
                                model,
                                image,
                                class_names
                            )

                            best_result = results[0]

                            predicted_class = best_result["class"]
                            confidence = best_result["confidence"]

                            crop_name = get_crop_name(predicted_class)
                            disease_name = get_disease_name(predicted_class)

                            new_record = {
                                "date": datetime.now().strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                ),
                                "crop": crop_name,
                                "disease": disease_name,
                                "confidence": confidence
                            }

                            history.append(new_record)
                            save_history(history)

                        st.success("✅ Analysis completed successfully!")

                        st.markdown("### 🎯 AI Prediction Result")

                        col1, col2 = st.columns(2)

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric(
                                "🌱 Crop Detected",
                                crop_name
                            )

                        with col2:
                            st.metric(
                                "🦠 Detected Condition",
                                disease_name
                            )

                        st.metric(
                            "🎯 AI Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.progress(
                            min(max(confidence / 100, 0.0), 1.0)
                        )

                        st.progress(
                            min(max(confidence / 100, 0.0), 1.0)
                        )

                        st.progress(
                            min(max(confidence / 100, 0.0), 1.0)
                        )

                        if "healthy" in disease_name.lower():
                            st.success(
                                "The model classified this image as healthy."
                            )
                        else:
                            st.warning(
                                "The model detected a possible disease. "
                                "Confirm the result with a crop specialist."
                            )

                        st.divider()

                        for index, result in enumerate(results, start=1):

                            pretty_name = (
                                result["class"]
                                .replace("___", " — ")
                                .replace("_", " ")
                                .title()
                            )

                            st.write(
                                f"🏆 **{index}. {pretty_name}**"
                            )

                            st.progress(
                                min(max(result["confidence"] / 100, 0.0), 1.0)
                            )

                            st.caption(
                                f"Confidence: {result['confidence']:.2f}%"
                            )

                            st.progress(
                                min(
                                    max(result["confidence"] / 100, 0.0),
                                    1.0
                                )
                            )

                        st.divider()

                        st.subheader("🌿 Plant Health Guidance")

                        clean_disease_name = (
                            disease_name.split("___")[-1]
                            .replace("_", " ")
                            .title()
                        )

                        if clean_disease_name in treatment_data:

                            disease_info = treatment_data[clean_disease_name]

                            st.write(disease_info["description"])

                            st.write("**Possible Symptoms:**")
                            show_bullet_list(disease_info["symptoms"])

                            st.write("**General Management:**")
                            show_bullet_list(disease_info["treatment"])

                        else:
                            st.info(
                                "Follow good crop care practices and "
                                "consult a local agriculture expert "
                                "if symptoms are visible."
                            )

                        st.caption(
                            "AI predictions are estimates and are not "
                            "a substitute for expert diagnosis."
                        )

                        # PDF Prediction Report
                        pdf_buffer = BytesIO()
                        pdf_canvas = canvas.Canvas(
                            pdf_buffer,
                            pagesize=A4
                        )

                        pdf_canvas.setFont("Helvetica-Bold", 20)
                        pdf_canvas.drawString(
                            50, 800, "AgroScan AI - Prediction Report"
                        )

                        pdf_canvas.setFont("Helvetica", 12)
                        pdf_canvas.drawString(
                            50, 750, f"Crop: {crop_name}"
                        )
                        pdf_canvas.drawString(
                            50, 725, f"Disease: {clean_disease_name}"
                        )
                        pdf_canvas.drawString(
                            50, 700, f"AI Confidence: {confidence:.2f}%"
                        )

                        pdf_canvas.drawString(
                            50, 660, "Plant Health Guidance:"
                        )

                        if clean_disease_name in treatment_data:
                            report_info = treatment_data[clean_disease_name]

                            pdf_canvas.drawString(
                                50, 630, "Description:"
                            )
                            pdf_canvas.drawString(
                                50, 610,
                                report_info["description"][:90]
                            )

                            pdf_canvas.drawString(
                                50, 570, "Management Tips:"
                            )

                            y_position = 545

                            for tip in report_info["treatment"][:5]:
                                pdf_canvas.drawString(
                                    60, y_position, "- " + tip[:85]
                                )
                                y_position -= 25

                        pdf_canvas.save()
                        pdf_buffer.seek(0)

                        st.divider()

                        col1, col2, col3 = st.columns([1, 2, 1])

                        with col2:
                            st.download_button(
                                label="📄 Download PDF Report",
                                data=pdf_buffer.getvalue(),
                                file_name="AgroScan_AI_Report.pdf",
                                mime="application/pdf",
                                width="stretch"
                            )

                    except Exception as error:
                        st.error("Prediction error: " + str(error))


# ==================================================
# 12. CROP INFORMATION
# ==================================================

elif page == "Crop Information":

    st.markdown("""
<div class="hero">
    <h1>🌾 Crop Information</h1>
    <p>Explore crop details, growing conditions and farming tips</p>
</div>
""", unsafe_allow_html=True)

    selected_crop = st.selectbox(
        "Select a Crop",
        list(crop_data.keys())
    )

    st.divider()

    show_crop_information(selected_crop)


# ==================================================
# 13. DISEASE TREATMENT
# ==================================================

elif page == "Disease Treatment":

    st.markdown("""
<div class="hero">
    <h1>🦠 Disease Treatment & Prevention</h1>
    <p>Learn about crop diseases, symptoms, treatment and prevention</p>
</div>
""", unsafe_allow_html=True)

    selected_disease = st.selectbox(
        "Select a Disease",
        list(treatment_data.keys())
    )

    disease_info = treatment_data[selected_disease]

    st.subheader("📖 Disease Description")
    st.write(disease_info["description"])

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("⚠️ Possible Symptoms")
        show_bullet_list(disease_info["symptoms"])

    with col2:
        st.subheader("🌿 General Management")
        show_bullet_list(disease_info["treatment"])

    st.warning(
        "Treatment depends on crop, location and disease severity. "
        "Confirm the diagnosis and consult a qualified local expert "
        "before applying pesticides or fungicides."
    )


# ==================================================
# 14. FERTILIZER RECOMMENDATION
# ==================================================

elif page == "Fertilizer Recommendation":

    st.markdown("""
<div class="hero">
    <h1>🧪 Fertilizer Recommendation</h1>
    <p>Get smart fertilizer suggestions for healthier crop growth</p>
</div>
""", unsafe_allow_html=True)

    st.write(
        "Select a crop to view general fertilizer and soil nutrition guidance."
    )

    selected_crop = st.selectbox(
        "Choose Crop",
        list(fertilizer_data.keys())
    )

    fertilizer = fertilizer_data[selected_crop]

    st.divider()

    st.subheader("🌱 Recommendation")
    st.success(fertilizer["recommendation"])

    st.subheader("📋 Fertilizer Tips")
    show_bullet_list(fertilizer["tips"])

    st.info(
        "For accurate fertilizer quantities, use a soil test and "
        "local agricultural recommendations. This page does not "
        "calculate exact fertilizer doses."
    )


# ==================================================
# 15. IRRIGATION MANAGEMENT
# ==================================================

elif page == "Irrigation Management":

    st.markdown("""
<div class="hero">
    <h1>💧 Irrigation Management</h1>
    <p>Manage crop watering and improve water efficiency</p>
</div>
""", unsafe_allow_html=True)

    st.write(
        "Select your crop and soil condition to explore general watering guidance."
    )

    selected_crop = st.selectbox(
        "Select Crop",
        list(crop_data.keys())
    )

    soil_condition = st.selectbox(
        "Current Soil Condition",
        ["Dry", "Slightly Moist", "Very Wet"]
    )

    st.divider()

    st.subheader("🌱 Crop Water Guidance")

    st.info(
        f"General water guidance for {selected_crop}: "
        f"{crop_data[selected_crop]['water']}"
    )

    if soil_condition == "Dry":
        st.warning(
            "Soil is dry. Check root-zone moisture and consider "
            "watering if the crop needs it."
        )

    elif soil_condition == "Slightly Moist":
        st.success(
            "Soil has some moisture. Continue monitoring before "
            "the next irrigation."
        )

    else:
        st.warning(
            "Soil is very wet. Avoid additional watering until "
            "drainage and moisture conditions are checked."
        )

    st.subheader("💡 Water-Saving Tips")

    show_bullet_list([
        "Water near the plant roots.",
        "Avoid unnecessary overwatering.",
        "Check soil moisture regularly.",
        "Improve field drainage.",
        "Use suitable irrigation methods for your crop."
    ])

    st.caption(
        "Actual irrigation needs depend on soil, crop stage, "
        "temperature and local weather."
    )


# ==================================================
# 16. WEATHER GUIDANCE
# ==================================================

elif page == "Weather Guidance":

    st.markdown("""
<div class="hero">
    <h1>🌤️ Weather & Crop Guidance</h1>
    <p>Get weather-related guidance for better crop growth</p>
</div>
""", unsafe_allow_html=True)

    st.write(
        "Enter your local weather conditions to receive general crop-care guidance."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-10.0,
            max_value=60.0,
            value=25.0
        )

    with col2:
        humidity = st.slider(
            "Humidity (%)",
            min_value=0,
            max_value=100,
            value=50
        )

    with col3:
        rainfall = st.number_input(
            "Recent Rainfall (mm)",
            min_value=0.0,
            max_value=500.0,
            value=0.0
        )

    if st.button("Get Weather Guidance", type="primary"):

        st.divider()

        st.subheader("🌱 Weather Analysis")

        st.write(f"Temperature: {temperature} °C")
        st.write(f"Humidity: {humidity}%")
        st.write(f"Rainfall: {rainfall} mm")

        if temperature >= 35:
            st.warning(
                "High temperature entered. Monitor crop water stress "
                "and check soil moisture."
            )

        elif temperature <= 5:
            st.warning(
                "Low temperature entered. Check whether the crop "
                "needs protection from cold conditions."
            )

        else:
            st.success(
                "Temperature is within a moderate range for this "
                "general guidance tool."
            )

        if humidity >= 80:
            st.warning(
                "High humidity may increase the risk of some crop "
                "diseases. Monitor leaves regularly."
            )

        if rainfall >= 20:
            st.info(
                "Rainfall entered is considerable. Check field "
                "drainage and avoid unnecessary irrigation."
            )

        elif rainfall == 0:
            st.info(
                "No recent rainfall entered. Monitor soil moisture "
                "to decide whether irrigation is needed."
            )

        st.caption(
            "These are user-entered weather values, not live weather data "
            "or a location-based forecast."
        )


# ==================================================
# 17. PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.markdown("""
    <div class="hero">
        <h1>📋 Prediction History</h1>
        <p>Track and review your previous crop disease predictions</p>
    </div>
    """, unsafe_allow_html=True)

    if history:

        total_records = len(history)

        healthy_records = sum(
            1 for item in history
            if "healthy" in item.get("disease", "").lower()
        )

        disease_records = total_records - healthy_records

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("📊 Total Predictions", total_records)

        with col2:
            st.metric("🌿 Healthy Results", healthy_records)

        with col3:
            st.metric("⚠️ Disease Results", disease_records)

        st.divider()

        st.subheader("📑 Previous Prediction Records")

        search_text = st.text_input(
            "🔍 Search Prediction",
            placeholder="Search crop or disease name..."
        )

        filter_type = st.selectbox(
            "📂 Filter Predictions",
            ["All Predictions", "Healthy Only", "Disease Only"]
        )

        filtered_history = []

        for item in reversed(history):
            crop = item.get("crop", "").strip()
            disease = item.get("disease", "Unknown")
            is_healthy = "healthy" in disease.lower()

            matches_search = (
                search_text.lower() in crop.lower()
                or search_text.lower() in disease.lower()
            )

            matches_filter = (
                filter_type == "All Predictions"
                or (filter_type == "Healthy Only" and is_healthy)
                or (filter_type == "Disease Only" and not is_healthy)
            )

            if matches_search and matches_filter:
                filtered_history.append(item)

        st.caption(
            f"Showing {len(filtered_history)} of {total_records} predictions"
        )
        csv_buffer = StringIO()
        writer = csv.writer(csv_buffer)

        writer.writerow(["Date", "Crop", "Disease", "Confidence"])

        for item in filtered_history:
            writer.writerow([
                item.get("date", ""),
                item.get("crop", ""),
                item.get("disease", ""),
                item.get("confidence", 0)
            ])

        st.download_button(
            label="📥 Export History to CSV",
            data=csv_buffer.getvalue(),
            file_name="AgroScan_Prediction_History.csv",
            mime="text/csv"
        )
        if not filtered_history:
            st.info("🔍 No predictions found. Try changing your search or filter.")
        for index, item in enumerate(filtered_history, start=1):

            crop = item.get("crop", "Unknown")
            disease = item.get("disease", "Unknown")
            date = item.get("date", "Not available")
            confidence = item.get("confidence", 0)

            is_healthy = "healthy" in disease.lower()

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"### 🌱 {crop}")
                    st.write(f"**Condition:** {disease}")
                    st.caption(f"📅 Prediction Date: {date}")
                    st.caption(f"📋 Record No: {index}")

                with col2:
                    st.markdown("**🎯 AI Confidence Score**")
                    st.markdown(
                        f"<h2 style='color:#218838; margin:0;'>{confidence:.2f}%</h2>",
                        unsafe_allow_html=True
                    )

                    st.progress(min(max(float(confidence) / 100, 0.0), 1.0))

                    if is_healthy:
                        st.success("Healthy")
                    else:
                        st.warning("Disease Detected")

        st.divider()

        if st.button("🗑️ Clear Prediction History", type="primary"):

            save_history([])
            history = []

            st.success("Prediction history cleared.")
            st.rerun()

    else:
        st.info(
            "No prediction history found. Analyze a leaf image "
            "to create your first record."
        )




# ==================================================
# 18. ABOUT PROJECT
# ==================================================


elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <h1>🌱 About AgroScan AI</h1>
        <p>Smart AI-Powered Crop Disease Detection & Agriculture Assistant</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📖 Project Overview")

    st.write(
        "AgroScan AI is an intelligent agriculture application "
        "developed using Python and Artificial Intelligence. "
        "It helps users identify possible crop diseases through "
        "leaf images and provides useful agricultural guidance."
    )

    st.divider()

    st.subheader("🎯 Project Objectives")

    objectives = [
        "Detect possible crop diseases using an AI model.",
        "Display the top three prediction results.",
        "Provide crop information and disease guidance.",
        "Recommend fertilizer and irrigation practices.",
        "Store and manage prediction history."
    ]

    for objective in objectives:
        st.markdown(f"✅ {objective}")

    st.divider()

    st.subheader("🛠️ Technologies Used")

    col1, col2, col3 = st.columns(3)

    col1.info("🐍 Python")
    col2.info("🎨 Streamlit")
    col3.info("🧠 TensorFlow / Keras")

    col1, col2, col3 = st.columns(3)

    col1.info("🔢 NumPy")
    col2.info("🖼️ Pillow")
    col3.info("📁 JSON")

    st.divider()

    st.subheader("🌿 Main Features")

    features = [
        "AI Crop Disease Detection",
        "Crop Information",
        "Disease Treatment & Prevention",
        "Fertilizer Recommendation",
        "Irrigation Management",
        "Weather Guidance",
        "Prediction History",
        "Dashboard Statistics"
    ]

    for feature in features:
        st.markdown(f"🌱 {feature}")

    st.divider()

    st.subheader("⚠️ Important Disclaimer")

    st.warning(
        "AI predictions and agricultural guidance are informational. "
        "They should not replace laboratory diagnosis, soil testing, "
        "or advice from qualified local agriculture specialists."
    )

    st.success("🌱 Thank you for using AgroScan AI!")



# ==================================================
# 19. FOOTER
# ==================================================

st.divider()

st.markdown(
    "<p style='text-align:center; color:#64806a;'>"
    "🌱 AgroScan AI | Smart Agriculture Assistant"
    "</p>",
    unsafe_allow_html=True
)
