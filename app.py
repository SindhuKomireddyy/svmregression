import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================
# PAGE TITLE
# =========================
st.set_page_config(page_title="SVR Regression App", layout="centered")

st.title("Support Vector Regression (SVR)")
st.write("Predict Salary based on Years of Experience")

# =========================
# CREATE DATASET
# =========================
data = {
    "YearsExperience": [1,2,3,4,5,6,7,8,9,10],
    "Salary": [30000,35000,40000,50000,60000,65000,70000,80000,90000,100000]
}

df = pd.DataFrame(data)

st.subheader("Dataset")
st.dataframe(df)

# =========================
# INPUT & OUTPUT
# =========================
X = df[["YearsExperience"]]
y = df["Salary"]

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# FEATURE SCALING
# =========================
sc_X = StandardScaler()
sc_y = StandardScaler()

X_train = sc_X.fit_transform(X_train)
X_test = sc_X.transform(X_test)

y_train = sc_y.fit_transform(y_train.values.reshape(-1,1))

# =========================
# TRAIN MODEL
# =========================
model = SVR(kernel='rbf')

model.fit(X_train, y_train.ravel())

# =========================
# PREDICTION SECTION
# =========================
st.subheader("Predict Salary")

experience = st.number_input(
    "Enter Years of Experience",
    min_value=0.0,
    max_value=20.0,
    step=0.5
)

if st.button("Predict Salary"):

    # Scale input
    exp_scaled = sc_X.transform([[experience]])

    # Predict
    pred_scaled = model.predict(exp_scaled)

    # Convert back to original scale
    prediction = sc_y.inverse_transform(
        pred_scaled.reshape(-1,1)
    )

    st.success(f"Predicted Salary: ₹ {prediction[0][0]:,.2f}")

# =========================
# MODEL EVALUATION
# =========================
y_pred_scaled = model.predict(X_test)

y_pred = sc_y.inverse_transform(
    y_pred_scaled.reshape(-1,1)
)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Evaluation")

st.write(f"MAE: {mae:.2f}")
st.write(f"MSE: {mse:.2f}")
st.write(f"R2 Score: {r2:.2f}")

# =========================
# VISUALIZATION
# =========================
st.subheader("SVR Regression Graph")

fig, ax = plt.subplots()

# Original points
ax.scatter(X, y, color='red', label="Actual Data")

# Smooth curve
X_grid = np.arange(min(X.values), max(X.values), 0.1)
X_grid = X_grid.reshape((len(X_grid),1))

X_grid_scaled = sc_X.transform(X_grid)

y_grid_scaled = model.predict(X_grid_scaled)

y_grid = sc_y.inverse_transform(
    y_grid_scaled.reshape(-1,1)
)

ax.plot(X_grid, y_grid, color='blue', label="SVR Curve")

ax.set_title("SVR Regression")
ax.set_xlabel("Years of Experience")
ax.set_ylabel("Salary")

ax.legend()

st.pyplot(fig)