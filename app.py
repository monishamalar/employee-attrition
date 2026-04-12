from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_demo'

# Load models and preprocessor
try:
    preprocessor = joblib.load('models/preprocessor.pkl')
    performance_model = joblib.load('models/performance_model.pkl')
    attrition_model = joblib.load('models/attrition_model.pkl')
    print("Models and preprocessor loaded successfully.")
except Exception as e:
    print("Could not load models. Please ensure train_models.py has been run.")
    print("Error:", e)

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # Mock login: accept any user/pass
        username = request.form.get('username')
        session['user'] = username
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/index')
def index():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', user=session['user'])

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))
    
    try:
        # Extract features from form submission
        data = {
            'Department': [request.form.get('department')],
            'Gender': [request.form.get('gender')],
            'Job_Title': [request.form.get('job_title')],
            'Education_Level': [request.form.get('education_level')],
            'Age': [int(request.form.get('age', 30))],
            'Years_At_Company': [int(request.form.get('years_at_company', 1))],
            'Monthly_Salary': [float(request.form.get('monthly_salary', 5000))],
            'Work_Hours_Per_Week': [float(request.form.get('work_hours_per_week', 40))],
            'Projects_Handled': [int(request.form.get('projects_handled', 5))],
            'Overtime_Hours': [float(request.form.get('overtime_hours', 10))],
            'Sick_Days': [int(request.form.get('sick_days', 2))],
            'Remote_Work_Frequency': [int(request.form.get('remote_work_frequency', 20))],
            'Team_Size': [int(request.form.get('team_size', 10))],
            'Training_Hours': [int(request.form.get('training_hours', 20))],
            'Promotions': [int(request.form.get('promotions', 0))],
            'Employee_Satisfaction_Score': [float(request.form.get('employee_satisfaction_score', 3.0))]
        }
        
        df_input = pd.DataFrame(data)
        
        # Preprocess
        X_processed = preprocessor.transform(df_input)
        
        # Predict
        perf_pred = performance_model.predict(X_processed)[0]
        att_pred = attrition_model.predict(X_processed)[0]
        
        # Attrition is 1 (True) or 0 (False)
        attrition_text = "High Risk" if att_pred == 1 else "Low Risk"
        
        return render_template('result.html', performance_score=perf_pred, attrition_risk=attrition_text)

    except Exception as e:
        print("Prediction Error:", str(e))
        return redirect(url_for('dashboard'))

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
