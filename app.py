import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Decision Tree Classifier", layout="wide")

DATA_PATH = "data/dataset.csv"
MODEL_PATH = "models/decision_tree_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

st.title("🌳 Decision Tree Classifier (Advanced)")

# ---------------- DEFAULT DATASET ----------------
@st.cache_data
def load_default_data():
    from sklearn.datasets import load_iris
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target
    df.to_csv(DATA_PATH, index=False)
    return df

# ---------------- DATA SOURCE OPTION ----------------
choice = st.radio("📌 Dataset Source", ["Use Default Dataset", "Upload CSV"])

df = None

if choice == "Upload CSV":
    file = st.file_uploader("Upload your dataset", type=["csv"])
    if file:
        df = pd.read_csv(file)
        df.to_csv(DATA_PATH, index=False)
else:
    df = load_default_data()

# ---------------- MAIN APP ----------------
if df is not None:

    st.subheader("📊 Dataset Preview")
    st.dataframe(df.head())

    target_col = st.selectbox("🎯 Target Column", df.columns)

    feature_cols = st.multiselect(
        "📌 Feature Columns",
        [c for c in df.columns if c != target_col],
        default=[c for c in df.columns if c != target_col]
    )

    if feature_cols and target_col:

        X = df[feature_cols]
        y = df[target_col]

        # ---------------- ENCODE TARGET ----------------
        le = LabelEncoder()
        y = le.fit_transform(y)

        # ---------------- HYPERPARAMETERS ----------------
        st.sidebar.header("⚙️ Hyperparameters")

        max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
        min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
        criterion = st.sidebar.selectbox("Criterion", ["gini", "entropy"])

        test_size = st.slider("🧪 Test Size", 0.1, 0.5, 0.2)

        # ---------------- TRAIN ----------------
        if st.button("🚀 Train Model"):

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                criterion=criterion,
                random_state=42
            )

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # ---------------- SAVE MODEL ----------------
            joblib.dump(model, MODEL_PATH)
            joblib.dump(le, ENCODER_PATH)

            st.success("💾 Model saved successfully!")

            # ---------------- METRICS ----------------
            acc = accuracy_score(y_test, y_pred)
            st.success(f"🎯 Accuracy: {acc:.2f}")

            # ---------------- CONFUSION MATRIX ----------------
            st.subheader("📉 Confusion Matrix")

            cm = confusion_matrix(y_test, y_pred)

            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig)

            # ---------------- CLASS REPORT ----------------
            st.subheader("📄 Classification Report")
            st.text(classification_report(y_test, y_pred))

            # ---------------- FEATURE IMPORTANCE ----------------
            st.subheader("📊 Feature Importance")

            importances = model.feature_importances_

            fig2, ax2 = plt.subplots()
            ax2.barh(feature_cols, importances)
            ax2.set_xlabel("Importance")
            st.pyplot(fig2)

            st.session_state["features"] = feature_cols

    # ---------------- PREDICTION ----------------
    if os.path.exists(MODEL_PATH):

        st.sidebar.header("🔮 Prediction Panel")

        model = joblib.load(MODEL_PATH)
        le = joblib.load(ENCODER_PATH)

        features = st.session_state.get("features", [])

        inputs = []

        for col in features:
            inputs.append(st.sidebar.number_input(col, value=0.0))

        if st.sidebar.button("Predict"):

            input_data = np.array(inputs).reshape(1, -1)
            prediction = model.predict(input_data)

            prediction = le.inverse_transform(prediction)

            st.sidebar.success(f"🌳 Prediction: {prediction[0]}")

else:
    st.warning("📌 Please load dataset")