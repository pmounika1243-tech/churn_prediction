import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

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

# 2. Encode the target column Churn (Yes -> 1, No -> 0)
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 3. Encode categorical columns using pd.get_dummies() with drop_first=True
categorical_cols = [
    'gender',
    'PhoneService',
    'InternetService',
    'Contract',
    'PaperlessBilling',
    'PaymentMethod'
]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# 4. Separate the data into X and y
X = df.drop(columns=['Churn'])
y = df['Churn']

# 5. Split into train and test sets (80% train, 20% test, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train a LogisticRegression model with max_iter=1000
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7. Predict and print evaluation metrics
y_pred = model.predict(X_test)

print("=== Test Set Accuracy ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=['Stay', 'Churn']))
