import pandas as pd
from sklearn.linear_model import LogisticRegression

# 1. Load and clean churnguard_data.csv (Task 2 steps)
df = pd.read_csv('churnguard_data.csv')
df = df.drop(columns=['customerID'])
df = df.drop_duplicates()

df['gender'] = df['gender'].str.strip()
df['PaymentMethod'] = df['PaymentMethod'].str.strip()

for col in ['Churn', 'PhoneService', 'PaperlessBilling']:
    df[col] = df[col].str.strip().str.title()

contract_map = {
    'month-to-month': 'Month-to-month',
    'month to month': 'Month-to-month',
    'monthly': 'Month-to-month',
    'one year': 'One year',
    '1 year': 'One year',
    'two year': 'Two year',
    '2 year': 'Two year'
}
df['Contract'] = df['Contract'].str.strip().str.lower().map(contract_map)

internet_map = {
    'dsl': 'DSL',
    'fiber optic': 'Fiber optic',
    'fiberoptic': 'Fiber optic',
    'fibre optic': 'Fiber optic',
    'no': 'No',
    'none': 'No'
}
df['InternetService'] = (
    df['InternetService']
    .fillna('No')
    .str.strip()
    .str.lower()
    .map(internet_map)
)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df[(df['tenure'] > 0) | (df['tenure'].isna())]
df = df[(df['MonthlyCharges'].between(10, 200)) | (df['MonthlyCharges'].isna())]

df['MonthlyCharges'] = df['MonthlyCharges'].fillna(df['MonthlyCharges'].mean())
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].mean())
df['tenure'] = df['tenure'].fillna(round(df['tenure'].median())).astype(int)

# 2. Encode Churn (Yes -> 1, No -> 0) and ordinal Contract (0, 1, 2)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df['Contract'] = df['Contract'].map({
    'Month-to-month': 0,
    'One year': 1,
    'Two year': 2
})

# 3. Train LogisticRegression on the full cleaned dataset using the 5 selected features
features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen', 'Contract']
X = df[features]
y = df['Churn']

model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# 4. Collect inputs from the user
tenure = int(input("Enter tenure (months): "))
monthly_charges = float(input("Enter Monthly Charges: "))
total_charges = float(input("Enter Total Charges: "))
senior_citizen = int(input("Senior Citizen? (1 = Yes, 0 = No): "))
contract = int(input("Contract type (0 = Month-to-month, 1 = One year, 2 = Two year): "))

# 5. Format input as a DataFrame matching the training feature names and predict
user_input = pd.DataFrame([{
    'tenure': tenure,
    'MonthlyCharges': monthly_charges,
    'TotalCharges': total_charges,
    'SeniorCitizen': senior_citizen,
    'Contract': contract
}])

prediction = model.predict(user_input)[0]

# 6. Print the result
if prediction == 1:
    print("Prediction: This customer is likely to CHURN.")
else:
    print("Prediction: This customer is likely to STAY.")
