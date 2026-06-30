import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
from PIL import Image

# Set page config
st.set_page_config(
    page_title="Brain Stroke Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #FF6B6B;
        margin-bottom: 30px;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .high-risk {
        background-color: #ffcccc;
        border-left: 5px solid #FF0000;
    }
    .medium-risk {
        background-color: #fff3cd;
        border-left: 5px solid #FFC107;
    }
    .low-risk {
        background-color: #d4edda;
        border-left: 5px solid #28A745;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    """Load saved models and encoders"""
    try:
        with open('stroke_prediction_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('label_encoders.pkl', 'rb') as f:
            encoders = pickle.load(f)
        return model, scaler, encoders
    except FileNotFoundError:
        st.error("Model files not found. Please ensure model files are in the application directory.")
        return None, None, None

def load_prediction_history():
    """Load prediction history from CSV"""
    if os.path.exists('prediction_history.csv'):
        return pd.read_csv('prediction_history.csv')
    return pd.DataFrame()

def save_prediction(prediction_data):
    """Save prediction to history"""
    history = load_prediction_history()
    history = pd.concat([history, prediction_data], ignore_index=True)
    history.to_csv('prediction_history.csv', index=False)

def get_risk_level(confidence):
    """Determine risk level based on confidence score"""
    if confidence >= 0.8:
        return "🔴 High Risk"
    elif confidence >= 0.5:
        return "🟡 Medium Risk"
    else:
        return "🟢 Low Risk"

def main():
    # Header
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<h1 class="main-header">🧠 Brain Stroke Prediction</h1>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Load models
    model, scaler, encoders = load_models()
    
    if model is None:
        st.warning("Application is in demo mode - models could not be loaded.")
        st.info("To use the full application, ensure the model files are present.")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select Page:", ["Prediction", "History", "About"])
    
    if page == "Prediction":
        st.subheader("Patient Information & Prediction")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("### Demographics")
            age = st.slider("Age", 0, 120, 50)
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Marital Status", ["Never married", "Married"])
        
        with col2:
            st.write("### Medical History")
            hypertension = st.checkbox("Hypertension", False)
            heart_disease = st.checkbox("Heart Disease", False)
            smoking_status = st.selectbox("Smoking Status", ["never smoked", "formerly smoked", "smokes"])
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.write("### Lifestyle & Location")
            work_type = st.selectbox("Work Type", ["Govt_job", "Private", "Self-employed", "children"])
            residence_type = st.selectbox("Residence Type", ["Urban", "Rural"])
        
        with col4:
            st.write("### Health Metrics")
            avg_glucose_level = st.number_input("Average Glucose Level", 50, 300, 150)
            bmi = st.number_input("BMI (Body Mass Index)", 10, 50, 25)
        
        st.markdown("---")
        
        if st.button("🔮 Predict Stroke Risk", use_container_width=True):
            # Prepare data for prediction
            input_data = {
                'age': age,
                'gender': 1 if gender == "Male" else 0,
                'hypertension': 1 if hypertension else 0,
                'heart_disease': 1 if heart_disease else 0,
                'married': 1 if married == "Married" else 0,
                'work_type': work_type,
                'residence_type': residence_type,
                'avg_glucose_level': avg_glucose_level,
                'bmi': bmi,
                'smoking_status': smoking_status
            }
            
            if model is not None:
                try:
                    # Prepare features for model
                    features = np.array([
                        age, input_data['gender'], input_data['hypertension'], 
                        input_data['heart_disease'], input_data['married'],
                        1 if work_type == "Govt_job" else (2 if work_type == "Private" else (3 if work_type == "Self-employed" else 0)),
                        1 if residence_type == "Urban" else 0,
                        avg_glucose_level, bmi,
                        1 if smoking_status == "formerly smoked" else (2 if smoking_status == "smokes" else 0)
                    ]).reshape(1, -1)
                    
                    # Scale features
                    features_scaled = scaler.transform(features)
                    
                    # Make prediction
                    prediction = model.predict(features_scaled)[0]
                    confidence = max(model.predict_proba(features_scaled)[0])
                    
                    risk_level = get_risk_level(confidence)
                    prediction_text = "Yes - Stroke Risk Detected" if prediction == 1 else "No - Low Stroke Risk"
                    
                    # Display results
                    st.markdown("---")
                    st.write("### Prediction Results")
                    
                    result_col1, result_col2, result_col3 = st.columns(3)
                    
                    with result_col1:
                        if prediction == 1:
                            st.markdown(f'<div class="prediction-box high-risk"><h3>⚠️ Prediction</h3><p>{prediction_text}</p></div>', 
                                      unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="prediction-box low-risk"><h3>✅ Prediction</h3><p>{prediction_text}</p></div>', 
                                      unsafe_allow_html=True)
                    
                    with result_col2:
                        st.metric("Confidence Score", f"{confidence:.2%}")
                    
                    with result_col3:
                        st.write(f"### {risk_level}")
                    
                    # Save prediction
                    prediction_record = pd.DataFrame({
                        'timestamp': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
                        'age': [age],
                        'gender': [gender],
                        'hypertension': [input_data['hypertension']],
                        'heart_disease': [input_data['heart_disease']],
                        'married': [input_data['married']],
                        'work_type': [work_type],
                        'residence_type': [residence_type],
                        'avg_glucose_level': [avg_glucose_level],
                        'bmi': [bmi],
                        'smoking_status': [smoking_status],
                        'prediction': [prediction_text],
                        'confidence': [f"{confidence:.2f}"],
                        'risk_level': [risk_level]
                    })
                    save_prediction(prediction_record)
                    
                    st.success("✅ Prediction saved to history!")
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
            else:
                st.warning("Model not available for prediction. Please check model files.")
    
    elif page == "History":
        st.subheader("Prediction History")
        history = load_prediction_history()
        
        if len(history) > 0:
            st.write(f"Total predictions: {len(history)}")
            st.dataframe(history, use_container_width=True)
            
            # Statistics
            st.write("### Statistics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                high_risk = len(history[history['risk_level'].str.contains("High", na=False)])
                st.metric("High Risk Predictions", high_risk)
            
            with col2:
                medium_risk = len(history[history['risk_level'].str.contains("Medium", na=False)])
                st.metric("Medium Risk Predictions", medium_risk)
            
            with col3:
                low_risk = len(history[history['risk_level'].str.contains("Low", na=False)])
                st.metric("Low Risk Predictions", low_risk)
        else:
            st.info("No prediction history yet. Make a prediction to get started!")
    
    else:  # About page
        st.subheader("About This Application")
        
        st.write("""
        ## Brain Stroke Prediction System
        
        This application uses machine learning to predict the risk of stroke based on various health parameters.
        
        ### How It Works
        
        1. **Input Collection**: You provide patient health information
        2. **Feature Engineering**: The data is preprocessed and scaled
        3. **Model Prediction**: A trained Random Forest model predicts stroke risk
        4. **Risk Assessment**: Results are classified into risk levels
        5. **History Tracking**: All predictions are logged for reference
        
        ### Disclaimer
        
        ⚠️ **IMPORTANT**: This application is for educational purposes only. 
        It should NOT be used as a substitute for professional medical advice. 
        Always consult with a qualified healthcare professional for medical decisions.
        
        ### Features
        
        - 🎯 Real-time stroke risk prediction
        - 📊 Prediction history tracking
        - 🎨 User-friendly interface
        - 📈 Statistical analysis of predictions
        
        ### Health Parameters Considered
        
        - **Age**: Patient's age
        - **Gender**: Biological sex
        - **Hypertension**: History of high blood pressure
        - **Heart Disease**: Pre-existing heart conditions
        - **Marital Status**: Marital status
        - **Work Type**: Employment type
        - **Residence Type**: Urban or rural
        - **Glucose Level**: Average blood glucose
        - **BMI**: Body Mass Index
        - **Smoking Status**: Smoking habits
        
        ---
        
        **Created for Healthcare ML Education**
        """)

if __name__ == "__main__":
    main()
