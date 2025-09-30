import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# --- 1. Business Understanding ---
st.title("Interactive Simple Linear Regression")
st.markdown("""
This application demonstrates a simple linear regression problem following the CRISP-DM methodology.
- **Business Goal:** To understand the relationship between an independent variable (X) and a dependent variable (y) and to see how parameters like slope, intercept, noise, and sample size affect the regression model.
- **CRISP-DM Steps:** The process is embedded in this app: Data Generation (Understanding/Preparation), Modeling, and Evaluation.
""")

# --- 2. Data Understanding & Preparation ---
st.sidebar.header("Data Generation Parameters")
st.sidebar.markdown("Modify the parameters to see how they affect the data and the regression line.")

# Allow user to modify parameters
a = st.sidebar.slider("Slope (a)", -10.0, 10.0, 2.5, 0.1)
b = st.sidebar.slider("Intercept (b)", -10.0, 10.0, 1.0, 0.1)
noise = st.sidebar.slider("Noise", 0.0, 10.0, 2.0, 0.1)
num_points = st.sidebar.slider("Number of points", 10, 500, 100, 10)

st.header("2. Data Understanding and Preparation")
st.markdown(f"""
We generate synthetic data based on the equation **y = {a:.2f}x + {b:.2f} + noise**.
- **X:** An array of `{num_points}` points between 0 and 10.
- **y:** The corresponding y-values based on the linear equation, with random noise added.
""")

# Generate data
@st.cache_data
def generate_data(a, b, noise, num_points):
    X = np.linspace(0, 10, num_points)
    y_true = a * X + b
    y_actual = y_true + np.random.normal(0, noise, num_points)
    return X, y_true, y_actual

X, y_true, y_actual = generate_data(a, b, noise, num_points)
df = pd.DataFrame({'X': X, 'y_actual': y_actual, 'y_true': y_true})

st.write("Sample of the generated data:")
st.write(df.head())


# --- 3. Modeling ---
st.header("3. Modeling")
st.markdown("""
We use `scikit-learn`'s `LinearRegression` to fit a model to the generated data points (X, y_actual).
The model learns the best-fit line to represent the underlying relationship in the data.
""")

# Reshape X for scikit-learn
X_reshaped = X.reshape(-1, 1)

# Create and fit the model
model = LinearRegression()
model.fit(X_reshaped, y_actual)
y_pred = model.predict(X_reshaped)

# Get model coefficients
learned_a = model.coef_[0]
learned_b = model.intercept_

st.write(f"**Learned Model:** y = {learned_a:.2f}x + {learned_b:.2f}")


# --- 4. Evaluation ---
st.header("4. Evaluation")
st.markdown("""
We evaluate the model by visualizing it. The plot below shows:
- **Blue dots:** The noisy data points we generated.
- **Green line:** The "true" line (`y = ax + b`) that the data was generated from.
- **Red line:** The regression line predicted by our model.
""")

fig, ax = plt.subplots()
ax.scatter(X, y_actual, label='Noisy Data', alpha=0.6)
ax.plot(X, y_true, color='g', linestyle='--', label=f'True Line (y={a:.2f}x+{b:.2f})')
ax.plot(X, y_pred, color='r', label=f'Predicted Line (y={learned_a:.2f}x+{learned_b:.2f})')
ax.set_xlabel("X")
ax.set_ylabel("y")
ax.set_title("Simple Linear Regression")
ax.legend()
ax.grid(True)

st.pyplot(fig)

# --- 5. Deployment ---
st.header("5. Deployment")
st.markdown("""
This Streamlit application itself is the deployment of our model. It's an interactive web app where you can adjust the initial parameters and immediately see the impact on the data and the regression model.

To run this locally, you would use the command: `streamlit run app.py`
""")
