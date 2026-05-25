import os
import sqlite3
import joblib
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

# --- CONFIGURATION ---
FEATURE_ORDER = [
    'annual_income', 'credit_score', 'loan_amount', 
    'debt_to_income', 'employment_years', 'savings_balance'
]

if not os.path.exists('static'):
    os.makedirs('static')

# --- INITIALIZE ML ARTIFACTS ---
model = None
explainer = None

try:
    model = joblib.load('credit_model.pkl')
    # Load background data to ensure the explainer has a reference for base values
    background_data = joblib.load('shap_background.pkl')
    explainer = shap.TreeExplainer(model, data=background_data)
    print("AI Engine: Model and Explainer loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR: Could not load ML artifacts: {e}")

def init_db():
    conn = sqlite3.connect('database.db')
    conn.execute('''CREATE TABLE IF NOT EXISTS predictions 
                    (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                     input_data TEXT, result TEXT, prob REAL)''')
    conn.close()

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            if model is None or explainer is None:
                return "Internal Error: ML Engine not initialized.", 500

            # 1. Extract and validate data
            input_values = [float(request.form.get(f)) for f in FEATURE_ORDER]
            input_data = pd.DataFrame([input_values], columns=FEATURE_ORDER)

            # 2. Prediction Logic
            pred_idx = int(model.predict(input_data)[0])
            all_probs = model.predict_proba(input_data)[0]
            prob_display = round(float(all_probs[pred_idx]) * 100, 2)
            
            categories = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
            result = categories.get(pred_idx, "Unknown")

            # 3. FIXED SHAP GENERATION BLOCK
            plt.clf()
            
            # Get SHAP values for the current input
            shap_values = explainer.shap_values(input_data)
            expected_values = explainer.expected_value

            # Multi-class models return lists of arrays. We must pick the one 
            # corresponding to the class the model actually predicted.
            if isinstance(shap_values, list):
                # Standard for RandomForest/XGBoost multi-class
                current_shap_values = shap_values[pred_idx][0]
                current_base_value = expected_values[pred_idx]
            elif len(shap_values.shape) == 3:
                # Some newer SHAP versions return a single 3D array [sample, feature, class]
                current_shap_values = shap_values[0, :, pred_idx]
                current_base_value = expected_values[pred_idx]
            else:
                # Fallback for binary or 2D arrays
                current_shap_values = shap_values[0]
                current_base_value = expected_values

            # The signature MUST be: force_plot(base_value, shap_values, features)
            # We use input_data.iloc[0, :] to provide feature values for the labels
            force_plot = shap.force_plot(
                current_base_value,
                current_shap_values,
                input_data.iloc[0, :],
                matplotlib=True,
                show=False,
                plot_cmap=['#0ea5e9', '#ef4444'] # Blue for decreasing risk, Red for increasing
            )
            
            plt.savefig('static/shap_output.png', bbox_inches='tight', dpi=150)
            plt.close()

            # 4. Database Logging
            conn = sqlite3.connect('database.db')
            conn.execute("INSERT INTO predictions (input_data, result, prob) VALUES (?, ?, ?)",
                         (str(input_values), result, prob_display))
            conn.commit()
            conn.close()

            return render_template('index.html', result=result, prob=prob_display)

        except Exception as e:
            # Print to console for server-side debugging
            print(f"Prediction Error: {e}")
            return f"Prediction Error: {e}", 500

    return render_template('index.html', result=None)

if __name__ == '__main__':
    init_db()
    app.run(debug=True)