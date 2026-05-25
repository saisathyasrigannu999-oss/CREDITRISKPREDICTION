import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier # or XGBoost, etc.
from sklearn.model_selection import train_test_split

def prepare_data():
    # Load your dataset
    df = pd.read_csv('credit_data.csv') 
    
    X = df[['annual_income', 'credit_score', 'loan_amount', 
            'debt_to_income', 'employment_years', 'savings_balance']]
    y = df['risk_category'] # Ensure this has 0, 1, 2 for Low, Med, High
    
    # Define X_train here and RETURN it
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, y_train

def train_final_model():
    # 1. Get the data from the other function
    X_train, y_train = prepare_data()
    
    # 2. Initialize and train
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    # 3. Save the Model
    joblib.dump(model, 'credit_model.pkl')
    
    # 4. Save the SHAP background (NOW X_train is defined!)
    # We use the median of the training set as the baseline
    background_data = X_train.median().values.reshape(1, -1)
    joblib.dump(background_data, 'shap_background.pkl')
    
    print("Success: Model and SHAP background saved.")

if __name__ == "__main__":
    train_final_model()