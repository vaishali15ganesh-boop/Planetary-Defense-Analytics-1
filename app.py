import streamlit as st
import joblib
import lzma
import os
st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🪐",
    layout="wide"
)

st.title("🪐 Planetary Defense Analytics")
st.subheader("Asteroid Classification and Diameter Prediction")

st.write(
    "This application uses Machine Learning "
    "to classify asteroids and predict their diameter."
)

st.success("Streamlit application initialized successfully!")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    classification_model = joblib.load(
        os.path.join(BASE_DIR, "pha_smote_tuned_model.pkl")
    )

    regression_path = os.path.join(
        BASE_DIR, "diameter_random_forest_model.pkl.xz"
    )

    with lzma.open(regression_path, "rb") as f:
        regression_model = joblib.load(f)

    return classification_model, regression_model


classification_model, regression_model = load_models()

classification_defaults = joblib.load(
    os.path.join(BASE_DIR, "classification_defaults.pkl")
)

regression_defaults = joblib.load(
    os.path.join(BASE_DIR, "regression_defaults.pkl")
)

st.success("Both Machine Learning models loaded successfully!")

st.header("1. PHA Classification")

st.write(
    "Enter asteroid physical and orbital details "
    "to predict its Potentially Hazardous Asteroid status."
)

pha_input = {}

for col in classification_model.feature_names_in_:
    if col == "equinox":
        options = ["J2000"]
        pha_input[col] = st.selectbox(col, options)
    else:
        default_value = float(classification_defaults.get(col, 0.0))
        pha_input[col] = st.number_input(
            col,
            value=default_value
        )

if st.button("Predict PHA Status"):
    import pandas as pd

    input_df = pd.DataFrame([pha_input])
    prediction = classification_model.predict(input_df)[0]

    if prediction == 1:
        st.warning("Potentially Hazardous Asteroid (PHA)")
    else:
        st.success("Not Classified as PHA")

st.header("2. Asteroid Diameter Prediction")

st.write("Enter asteroid details to predict its diameter.")

diameter_input = {}

for col in regression_model.feature_names_in_:
    if col in ["neo", "pha", "equinox"]:
        options = ["Y", "N"] if col in ["neo", "pha"] else ["J2000"]
        diameter_input[col] = st.selectbox(
            f"Diameter - {col}", options
        )
    else:
        default_value = float(regression_defaults.get(col, 0.0))
        diameter_input[col] = st.number_input(
            f"Diameter - {col}",
            value=default_value
        )

if st.button("Predict Diameter"):
    import pandas as pd

    input_df = pd.DataFrame([diameter_input])
    prediction = regression_model.predict(input_df)[0]

    st.success(f"Predicted Asteroid Diameter: {prediction:.4f}")

