import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tensorflow.keras.models import load_model

# Load model and scalers
model = load_model("cnn_lstm_energy_model.keras")
scaler_X = joblib.load("scaler_X.pkl")
scaler_Y = joblib.load("scaler_Y.pkl")

# Streamlit UI
st.title("Energy Predictor over 900s")
st.write("Enter Import and Export Energy values to predict the next 900 seconds.")

# Input fields with proper float formatting
import_energy = st.number_input("Import Energy (MWh)", value=0.0, format="%.6f")
export_energy = st.number_input("Export Energy (MWh)", value=-0.0, format="%.6f")

if st.button("Predict"):
    # Prepare input
    example_input = np.array([[import_energy, export_energy]])
    Xs = scaler_X.transform(example_input)
    Xs = Xs.reshape((1, 1, Xs.shape[1]))

    # Predict
    pred_scaled = model.predict(Xs)
    pred = scaler_Y.inverse_transform(pred_scaled)[0]

    # Show predictions
    st.success("Full 900-second prediction generated")
    st.write("### Predicted 900 Values:")
    st.write(pred)  # full 900 values

    # Heatmap visualization
    st.subheader("Heatmap of Predicted Sequence")
    pred_2d = pred.reshape(1, -1)

    fig, ax = plt.subplots(figsize=(18, 2))
    sns.heatmap(
        pred_2d,
        cmap="coolwarm",
        cbar=True,
        xticklabels=100,  # tick every 100 seconds
        yticklabels=False,
        ax=ax
    )
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("")
    ax.set_title("Predicted 900-Second Heatmap")

    st.pyplot(fig)
