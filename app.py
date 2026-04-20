import math
import joblib
import pandas as pd
import streamlit as st

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="Storm Stage Predictor",
    page_icon="🌪️",
    layout="centered"
)

st.markdown("""
    <style>
        .main {
            background: linear-gradient(180deg, #f8fbff 0%, #eef6ff 100%);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 850px;
        }
        .title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #12344d;
            margin-bottom: 0.2rem;
        }
        .subtitle {
            color: #4f6b81;
            margin-bottom: 1.5rem;
        }
        .prediction-box {
            padding: 1rem 1.2rem;
            border-radius: 14px;
            background: white;
            border: 1px solid #dbe7f3;
            box-shadow: 0 4px 18px rgba(18, 52, 77, 0.08);
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🌪️ Storm Stage Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">A simple app to predict the stages of tropical cyclone.</div>',
    unsafe_allow_html=True
)

# -----------------------------
# Load model
# -----------------------------
MODEL_PATH = "best_random_forest_model.pkl"
model = joblib.load(MODEL_PATH)

# -----------------------------
# Input UI
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    season_label = st.selectbox("Season", ["Winter", "Spring", "Fall", "Summer"])
    lat = st.number_input("Latitude (LAT)", value=15.0, format="%.4f")
    lon = st.number_input("Longitude (LON)", value=60.0, format="%.4f")
    wind = st.number_input("Wind", min_value=0.0, value=35.0, format="%.2f")
    dist2land = st.number_input("Distance to Land (DIST2LAND)", min_value=0.0, value=250.0, format="%.2f")

with col2:
    storm_speed = st.number_input("Storm Speed", min_value=0.0, value=12.0, format="%.2f")
    storm_dir = st.slider("Storm Direction (degrees)", min_value=0, max_value=360, value=90)
    basin = st.selectbox("Basin", ["NI", "SI", "SP", "WP"])
    nature = st.selectbox("Nature", ["ET", "MX", "NR", "TS"])

# -----------------------------
# Feature engineering
# -----------------------------
season_map = {"Winter": 0, "Spring": 1, "Fall": 2, "Summer": 3}
season = season_map[season_label]

storm_dir_x = math.cos(math.radians(storm_dir))
storm_dir_y = math.sin(math.radians(storm_dir))

input_data = {
    "SEASON": season,
    "LAT": lat,
    "LON": lon,
    "WIND": wind,
    "DIST2LAND": dist2land,
    "STORM_SPEED": storm_speed,
    "STORM_DIR": storm_dir,
    "BASIN_NI": 1 if basin == "NI" else 0,
    "BASIN_SI": 1 if basin == "SI" else 0,
    "BASIN_SP": 1 if basin == "SP" else 0,
    "BASIN_WP": 1 if basin == "WP" else 0,
    "NATURE_ET": 1 if nature == "ET" else 0,
    "NATURE_MX": 1 if nature == "MX" else 0,
    "NATURE_NR": 1 if nature == "NR" else 0,
    "NATURE_TS": 1 if nature == "TS" else 0,
    "STORM_DIR_X": storm_dir_x,
    "STORM_DIR_Y": storm_dir_y
}

feature_order = [
    "SEASON", "LAT", "LON", "WIND", "DIST2LAND", "STORM_SPEED", "STORM_DIR",
    "BASIN_NI", "BASIN_SI", "BASIN_SP", "BASIN_WP",
    "NATURE_ET", "NATURE_MX", "NATURE_NR", "NATURE_TS",
    "STORM_DIR_X", "STORM_DIR_Y"
]

X_input = pd.DataFrame([input_data])[feature_order]

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Stage", use_container_width=True):
    prediction = model.predict(X_input)[0]

    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
    st.success(f"Predicted Stage: **{prediction}**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_input)[0]
        prob_df = pd.DataFrame({
            "Stage": model.classes_,
            "Probability": probs
        }).sort_values("Probability", ascending=False)

        st.write("### Prediction Probabilities")
        st.dataframe(prob_df, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

st.write("### Current Input")
st.dataframe(X_input, use_container_width=True)