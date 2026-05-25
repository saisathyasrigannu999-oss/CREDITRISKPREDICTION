import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)
num_samples = 1000

data = {
    'annual_income': np.random.randint(20000, 150000, num_samples),
    'credit_score': np.random.randint(300, 850, num_samples),
    'loan_amount': np.random.randint(5000, 100000, num_samples),
    'debt_to_income': np.random.uniform(0.1, 0.8, num_samples),
    'employment_years': np.random.randint(0, 25, num_samples),
    'savings_balance': np.random.randint(0, 50000, num_samples)
}

df = pd.DataFrame(data)

# Logic to assign risk_category (0: Low, 1: Medium, 2: High)
def assign_risk(row):
    # Calculate a simple "Risk Score"
    # Higher score = Better applicant (Lower Risk)
    score = (row['credit_score'] / 850) * 0.4 + \
            (row['annual_income'] / 150000) * 0.2 + \
            (1 - row['debt_to_income']) * 0.2 + \
            (row['employment_years'] / 25) * 0.1 + \
            (row['savings_balance'] / 50000) * 0.1
    
    if score > 0.7:
        return 0  # Low Risk
    elif score > 0.45:
        return 1  # Medium Risk
    else:
        return 2  # High Risk

df['risk_category'] = df.apply(assign_risk, axis=1)

# Save to CSV
df.to_csv('credit_data.csv', index=False)

print("File 'credit_data.csv' created successfully with 1000 samples.")
print(df['risk_category'].value_counts())