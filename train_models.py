import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import time
import os

print("Starting Model Training Pipeline...")

# 1. Load Data
file_path = "Extended_Employee_Performance_and_Productivity_Data.csv"
if not os.path.exists(file_path):
    print(f"Error: {file_path} not found.")
    exit()

print("Loading dataset...")
df = pd.read_csv(file_path)

# Drop non-predictive columns
cols_to_drop = ["Employee_ID", "Hire_Date"]
df = df.drop(columns=[col for col in cols_to_drop if col in df.columns], errors='ignore')

# Define features and targets
# Performance_Score is 1-5 (Classification)
# Resigned is True/False (Classification)
y_performance = df['Performance_Score']
y_resigned = df['Resigned'].astype(int)
X = df.drop(columns=['Performance_Score', 'Resigned'])

# Split the dataset
print("Splitting dataset into train and test sets...")
X_train, X_test, yp_train, yp_test, yr_train, yr_test = train_test_split(
    X, y_performance, y_resigned, test_size=0.2, random_state=42
)

# 2. Preprocessing
numeric_features = [
    'Age', 'Years_At_Company', 'Monthly_Salary', 'Work_Hours_Per_Week', 
    'Projects_Handled', 'Overtime_Hours', 'Sick_Days', 
    'Remote_Work_Frequency', 'Team_Size', 'Training_Hours', 
    'Promotions', 'Employee_Satisfaction_Score'
]
categorical_features = ['Department', 'Gender', 'Job_Title', 'Education_Level']

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# Fit preprocessor and transform training data to speed up model evaluation
# rather than running pipeline multiple times
print("Fitting preprocessor...")
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Save the preprocessor
os.makedirs("models", exist_ok=True)
joblib.dump(preprocessor, "models/preprocessor.pkl")
print("Saved preprocessor to models/preprocessor.pkl")

# 3. Models to test
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
    "Gradient Boosting (Hist)": HistGradientBoostingClassifier(random_state=42)
}

# Function to train and evaluate
def evaluate_models(X_train_p, y_tr, X_test_p, y_te, target_name):
    print(f"\n--- Evaluating Models for {target_name} ---")
    best_model = None
    best_acc = 0
    best_name = ""
    target_models = {}

    for name, model in models.items():
        start_time = time.time()
        print(f"Training {name}...")
        model.fit(X_train_p, y_tr)
        
        preds = model.predict(X_test_p)
        acc = accuracy_score(y_te, preds)
        elapsed = time.time() - start_time
        
        print(f"{name} -> Accuracy: {acc:.4f} (Time: {elapsed:.2f}s)")
        target_models[name] = model

        if acc > best_acc:
            best_acc = acc
            best_model = model
            best_name = name

    print(f"\n[!] Best Model for {target_name}: {best_name} (Accuracy: {best_acc:.4f})")
    
    # Save best model
    model_path = f"models/{target_name.lower().replace(' ', '_')}_model.pkl"
    joblib.dump(best_model, model_path)
    print(f"Saved {best_name} to {model_path}")
    
    return best_model

# Evaluate for Performance Score
evaluate_models(X_train_processed, yp_train, X_test_processed, yp_test, "Performance")

# Evaluate for Attrition (Resigned)
evaluate_models(X_train_processed, yr_train, X_test_processed, yr_test, "Attrition")

print("\nModel Training Complete!")
