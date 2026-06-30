import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.datasets import make_classification

# Create synthetic training data for demonstration
X, y = make_classification(n_samples=1000, n_features=10, n_informative=8, 
                           n_redundant=2, random_state=42)

# Train a Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=15)
model.fit(X, y)

# Create and fit a scaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create label encoders for categorical features
label_encoders = {
    'gender': LabelEncoder(),
    'work_type': LabelEncoder(),
    'smoking_status': LabelEncoder(),
    'residence_type': LabelEncoder()
}

# Fit encoders with sample data
for encoder_name, encoder in label_encoders.items():
    if encoder_name == 'gender':
        encoder.fit(['Male', 'Female'])
    elif encoder_name == 'work_type':
        encoder.fit(['Govt_job', 'Private', 'Self-employed', 'children'])
    elif encoder_name == 'smoking_status':
        encoder.fit(['never smoked', 'formerly smoked', 'smokes'])
    elif encoder_name == 'residence_type':
        encoder.fit(['Urban', 'Rural'])

# Save the model
with open('stroke_prediction_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save the scaler
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save the label encoders
with open('label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

print("✅ Model files created successfully!")
print("- stroke_prediction_model.pkl")
print("- scaler.pkl")
print("- label_encoders.pkl")
