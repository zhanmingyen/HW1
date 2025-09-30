# Simple Linear Regression Web App

This project is a simple web application that demonstrates linear regression. It is built with Python and Streamlit, and follows the CRISP-DM methodology.

## CRISP-DM Steps

The application is structured around the following CRISP-DM phases:

1.  **Business Understanding**: The goal is to visualize and understand how simple linear regression works and how it's affected by different parameters.
2.  **Data Understanding and Preparation**: The application generates synthetic data based on user-defined parameters (slope, intercept, noise, number of points).
3.  **Modeling**: A linear regression model is trained on the generated data using `scikit-learn`.
4.  **Evaluation**: The model is evaluated by plotting the original data, the true underlying line, and the model's predicted line.
5.  **Deployment**: The model is deployed as an interactive Streamlit web application.

## How to Run

1.  **Clone the repository (if applicable) or download the files.**

2.  **Install the dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the Streamlit application:**

    ```bash
    streamlit run app.py
    ```

    The application will open in your web browser.
