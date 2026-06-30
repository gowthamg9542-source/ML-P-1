# Brain Stroke Prediction

A machine learning application that predicts the likelihood of stroke risk based on patient health parameters.

## Features

- **Interactive Web Interface**: Built with Streamlit for easy user interaction
- **ML Model**: Trained classification model for stroke prediction
- **Prediction History**: Tracks all predictions made by the application
- **Data Preprocessing**: Includes scaler and label encoders for consistent data handling

## Installation

1. Clone or download the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the application:
```bash
streamlit run app.py
```

The application will be available at `http://localhost:8501`

## Input Features

- **Age**: Patient age in years
- **Gender**: Male or Female
- **Hypertension**: 0 (No) or 1 (Yes)
- **Heart Disease**: 0 (No) or 1 (Yes)
- **Married**: 0 (Never married) or 1 (Married)
- **Work Type**: Govt_job, Private, Self-employed, or children
- **Residence Type**: Urban or Rural
- **Avg Glucose Level**: Average glucose level in blood
- **BMI**: Body Mass Index
- **Smoking Status**: formerly smoked, never smoked, or smokes

## Model Information

The prediction model uses a Random Forest classifier trained on patient health data.

## Output

The application outputs:
- Stroke risk prediction (Yes/No)
- Confidence score (0-1)
- Risk level classification (Low, Medium, High)

## Files

- `app.py`: Main Streamlit application
- `stroke_prediction_model.pkl`: Trained ML model
- `scaler.pkl`: Feature scaler for normalization
- `label_encoders.pkl`: Encoders for categorical variables
- `prediction_history.csv`: Log of all predictions
- `assets/logo.png`: Application logo

## Author

Created for healthcare ML applications

## License

MIT License
