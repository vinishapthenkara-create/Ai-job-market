import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Page Configuration
st.set_page_config(page_title="AI Job Market Trends", layout="wide")


# --- 1. LOAD DATA ---
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("ai_job_dataset.csv")
        return df
    except FileNotFoundError:
        st.error("Error: 'ai_job_dataset.csv' not found. Please ensure the file is in the same folder.")
        return None


df = load_data()

if df is not None:
    # --- 2. PREPROCESSING & MODEL TRAINING ---
    # We use the core features identified in your notebook
    features = ['industry', 'employment_type', 'company_size']
    target = 'experience_level'


    @st.cache_resource
    def train_model(data):
        model_df = data[features + [target]].copy().dropna()

        # Encoding categorical variables
        encoders = {}
        for col in features + [target]:
            le = LabelEncoder()
            model_df[col] = le.fit_transform(model_df[col])
            encoders[col] = le

        X = model_df[features]
        y = model_df[target]

        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X, y)
        return clf, encoders


    model, encoders = train_model(df)

    # --- 3. STREAMLIT UI ---
    st.title("📈 AI Job Market Trend Analysis")

    tabs = st.tabs(["Dashboard", "Prediction Tool"])

    with tabs[0]:
        st.subheader("Market Insights")
        col1, col2 = st.columns(2)

        with col1:
            st.write("**Industry Distribution**")
            fig, ax = plt.subplots()
            df['industry'].value_counts().plot(kind='barh', ax=ax, color='skyblue')
            st.pyplot(fig)

        with col2:
            st.write("**Salary by Experience Level**")
            fig, ax = plt.subplots()
            sns.boxplot(x='experience_level', y='salary_usd', data=df, ax=ax)
            st.pyplot(fig)

    with tabs[1]:
        st.subheader("Predict Required Experience Level")
        st.info("Select job parameters to see the predicted market trend for experience level.")

        # User Inputs
        i_input = st.selectbox("Select Industry", encoders['industry'].classes_)
        e_input = st.selectbox("Employment Type", encoders['employment_type'].classes_)
        c_input = st.selectbox("Company Size", encoders['company_size'].classes_)

        if st.button("Predict"):
            # Transform input using the same encoders used in training
            input_encoded = np.array([
                encoders['industry'].transform([i_input])[0],
                encoders['employment_type'].transform([e_input])[0],
                encoders['company_size'].transform([c_input])[0]
            ]).reshape(1, -1)

            prediction = model.predict(input_encoded)
            result_label = encoders['experience_level'].inverse_transform(prediction)[0]

            st.success(f"### Predicted Experience Level: {result_label}")

            # Mapping for user-friendly explanation
            mapping_info = {"EN": "Entry Level", "MI": "Mid Level", "SE": "Senior Level", "EX": "Executive"}
            st.write(
                f"The model suggests this role typically requires **{mapping_info.get(result_label, result_label)}** expertise.")

else:
    st.warning("Please upload the 'ai_job_dataset.csv' to the project directory to proceed.")