import pandas as pd

# 1. Load churnguard_data.csv
df = pd.read_csv('churnguard_data.csv')

# 2. Drop the customerID column
df = df.drop(columns=['customerID'])

# 3. Remove duplicate rows
df = df.drop_duplicates()

# 4. Strip whitespace from gender and PaymentMethod
df['gender'] = df['gender'].str.strip()
df['PaymentMethod'] = df['PaymentMethod'].str.strip()

# 5. Standardise casing for Churn, PhoneService, and PaperlessBilling
for col in ['Churn', 'PhoneService', 'PaperlessBilling']:
    df[col] = df[col].str.strip().str.title()

# 6. Fix Contract — map all variations to Month-to-month, One year, or Two year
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

# 7. Fix InternetService — map all variations to DSL, Fiber optic, or No
internet_map = {
    'dsl': 'DSL',
    'fiber optic': 'Fiber optic',
    'fiberoptic': 'Fiber optic',
    'fibre optic': 'Fiber optic',
    'no': 'No',
    'none': 'No'
}
# Note: fillna('No') handles rows where pandas parsed "None" as NaN on load
df['InternetService'] = (
    df['InternetService']
    .fillna('No')
    .str.strip()
    .str.lower()
    .map(internet_map)
)

# 8. Fix TotalCharges — convert to numeric so junk becomes NaN
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# 9. Remove rows where tenure is zero or negative (keeping NaN rows to fill in step 11)
df = df[(df['tenure'] > 0) | (df['tenure'].isna())]

# 10. Remove rows where MonthlyCharges is < 10 or > 200 (keeping NaN rows to fill in step 11)
df = df[(df['MonthlyCharges'].between(10, 200)) | (df['MonthlyCharges'].isna())]

# 11. Fill missing values
df['MonthlyCharges'] = df['MonthlyCharges'].fillna(df['MonthlyCharges'].mean())
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].mean())
df['tenure'] = df['tenure'].fillna(round(df['tenure'].median())).astype(int)

# 12. Print the shape of the cleaned DataFrame
print("=== Cleaned Dataset Shape ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

# 13. Print missing value counts to confirm all issues are resolved
print("=== Missing Values Count ===")
print(df.isnull().sum())

