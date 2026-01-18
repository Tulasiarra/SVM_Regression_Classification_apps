import streamlit as st
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import requests
from datetime import datetime

from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------- Logger ----------------
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# ---------------- Session State ----------------
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

# ---------------- Folder Setup ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)

log("SVM Regression Application Started")

# ---------------- Page Config ----------------
st.set_page_config("End-to-End SVM Regression", layout="wide")
st.title("End-to-End SVM Regression Platform")

# ---------------- Sidebar ----------------
st.sidebar.header("SVR Hyperparameters")
kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])
C = st.sidebar.slider("C", 0.01, 10.0, 1.0)
epsilon = st.sidebar.slider("Epsilon", 0.01, 1.0, 0.1)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])

# ---------------- Step 1: Data Ingestion ----------------
st.header("Step 1: Data Ingestion")
option = st.radio("Choose Data Source", ["Download Dataset", "Upload CSV"])

df = None

if option == "Download Dataset":
    if st.button("Download Sample Regression Dataset"):
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"
        response = requests.get(url)
        raw_path = os.path.join(RAW_DIR, "tips.csv")

        with open(raw_path, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(raw_path)
        st.success("Dataset downloaded successfully")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        df = pd.read_csv(raw_path)
        st.success("File uploaded successfully")

# ---------------- Step 2: EDA ----------------
if df is not None:
    st.header("Step 2: Exploratory Data Analysis (EDA)")
    st.dataframe(df.head())
    st.write("Dataset Shape:", df.shape)
    st.write("Missing Values:", df.isnull().sum())

    numeric_df = df.select_dtypes(include=np.number)
    if not numeric_df.empty:
        fig, ax = plt.subplots()
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

# ---------------- Step 3: Data Cleaning ----------------
if df is not None:
    st.header("Step 3: Data Cleaning")
    strategy = st.selectbox("Missing Value Handling", ["Mean", "Median", "Drop Rows"])

    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean.dropna(inplace=True)
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col].fillna(df_clean[col].mean(), inplace=True)
            else:
                df_clean[col].fillna(df_clean[col].median(), inplace=True)

    st.session_state.df_clean = df_clean
    st.success("Data Cleaning Completed")

# ---------------- Step 4: Save Cleaned Data ----------------
if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("Please clean the data first")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_path = os.path.join(CLEANED_DIR, f"cleaned_{timestamp}.csv")
        st.session_state.df_clean.to_csv(clean_path, index=False)
        st.success("Cleaned dataset saved successfully")
        st.info(clean_path)
        log(f"Cleaned dataset saved at {clean_path}")

# ---------------- Step 5: Load Cleaned Dataset ----------------
st.header("Step 5: Load Cleaned Dataset")

files = os.listdir(CLEANED_DIR)
if files:
    selected = st.selectbox("Select Dataset", files)
    df_model = pd.read_csv(os.path.join(CLEANED_DIR, selected))
    st.dataframe(df_model.head())
else:
    st.warning("No cleaned datasets found")
    st.stop()

# ---------------- Step 6: Train SVM Regression ----------------
st.header("Step 6: Train SVM Regression Model")

target = st.selectbox("Select Target Column (NUMERIC)", df_model.columns)
y = df_model[target]

X = df_model.drop(columns=[target])
X = X.select_dtypes(include=np.number)

if X.empty:
    st.error("No numeric features available for regression")
    st.stop()

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = SVR(kernel=kernel, C=C, epsilon=epsilon, gamma=gamma)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------- Evaluation Metrics ----------------
st.subheader("Model Evaluation")

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.success("Model Trained Successfully")
st.write(f"Mean Squared Error (MSE): {mse:.4f}")
st.write(f"Mean Absolute Error (MAE): {mae:.4f}")
st.write(f"R² Score: {r2:.4f}")

log(f"SVR trained | R2 Score = {r2:.4f}")

# ---------------- Actual vs Predicted Plot ----------------
st.subheader("Actual vs Predicted Values")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual Values")
ax.set_ylabel("Predicted Values")
ax.set_title("Actual vs Predicted (SVR)")
st.pyplot(fig)
