import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
import librosa

# -------------------------
# Load Model & Scaler
# -------------------------
MODEL_PATH = "my_model.h5"
SCALER_PATH = "scaler.pkl"

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

st.set_page_config(page_title="Cough Detection", page_icon="🤧")
st.title("Cough Detection App 🤧")
st.write("Upload a cough audio file and enter patient details to get prediction.")

# -------------------------
# User Inputs
# -------------------------
age = st.number_input("Age", min_value=1, max_value=100, value=30)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])
resp_cond = st.checkbox("Respiratory Condition (e.g., Asthma, COPD)")
fever = st.checkbox("Fever / Muscle Pain")
cough_scaled = st.slider("Cough Severity (scaled 0-1)", 0.0, 1.0, 0.5)

# -------------------------
# Audio Upload
# -------------------------
audio_file = st.file_uploader("Upload cough audio (.wav or .mp3)", type=["wav", "mp3"])

mfcc_features = None
if audio_file is not None:
    st.audio(audio_file, format="audio/wav")

    # Load audio with librosa
    y, sr = librosa.load(audio_file, sr=22050)

    # Extract MFCCs
    n_mfcc = 13
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    # Mean across time
    mfcc_features = np.mean(mfcc.T, axis=0)

    st.write("✅ Extracted MFCC features:", mfcc_features.shape)

# -------------------------
# Predict Button
# -------------------------
if st.button("Predict"):
    if mfcc_features is None:
        st.error("⚠️ Please upload an audio file first.")
    else:
        # One-hot encoding for gender
        gender_female, gender_male, gender_other = 0, 0, 0
        if gender == "Female":
            gender_female = 1
        elif gender == "Male":
            gender_male = 1
        else:
            gender_other = 1

        # Boolean encoding
        resp_False, resp_True = (1,0) if not resp_cond else (0,1)
        fever_False, fever_True = (1,0) if not fever else (0,1)

        # Build feature vector (22 features)
        features = [
            cough_scaled,
            age,
            gender_female, gender_male, gender_other,
            resp_False, resp_True,
            fever_False, fever_True
        ] + list(mfcc_features)

        X_input = np.array(features).reshape(1, -1)

        # Apply scaler
        X_input = scaler.transform(X_input)

        # Predict
        prediction = model.predict(X_input)
        classes = ["Healthy", "COVID", "Other Disease"]

        # Show results
        st.subheader("🔎 Prediction Result")
        st.success(f"Prediction: **{classes[np.argmax(prediction)]}**")

        st.subheader("📊 Prediction Probabilities")
        st.bar_chart(prediction[0])
