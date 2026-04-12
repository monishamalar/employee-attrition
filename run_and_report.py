import pandas as pd
import joblib
from sklearn.metrics import classification_report
import os

print("--- Data Summary Report ---")
df = pd.read_csv('Extended_Employee_Performance_and_Productivity_Data.csv')

print("\n1. Data Shape:")
print(f"Total Rows: {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")

print("\n2. Dataset Description:")
desc = df.describe().to_string()
print(desc)

print("\n3. Target Distributions:")
print("\nPerformance Scores:")
print(df['Performance_Score'].value_counts(normalize=True).sort_index() * 100)

print("\nAttrition (Resigned):")
print(df['Resigned'].value_counts(normalize=True) * 100)

print("\n4. Model Evaluation Results:")
if os.path.exists('models/performance_model.pkl') and os.path.exists('models/attrition_model.pkl'):
    preprocessor = joblib.load('models/preprocessor.pkl')
    perf_model = joblib.load('models/performance_model.pkl')
    att_model = joblib.load('models/attrition_model.pkl')
    
    # Simple test evaluation on a small sample to show output
    from sklearn.model_selection import train_test_split
    X = df.drop(columns=['Performance_Score', 'Resigned', 'Employee_ID', 'Hire_Date'], errors='ignore')
    yp = df['Performance_Score']
    yr = df['Resigned'].astype(int)
    
    _, X_test, _, yp_test, _, yr_test = train_test_split(X, yp, yr, test_size=0.2, random_state=42)
    X_test_p = preprocessor.transform(X_test)
    
    print("\n[Performance Prediction Report]")
    p_preds = perf_model.predict(X_test_p)
    print(classification_report(yp_test, p_preds))
    
    print("\n[Attrition / Resigned Prediction Report]")
    r_preds = att_model.predict(X_test_p)
    print(classification_report(yr_test, r_preds))
else:
    print("Models not found. Please run train_models.py first.")
