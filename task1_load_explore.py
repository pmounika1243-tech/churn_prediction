import pandas as pd

# 1. Load churnguard_data.csv into a DataFrame
df = pd.read_csv('C:\\Users\\acer\\Desktop\\churn_prediction\\churnguard_data.csv')

# 2. Print the shape of the dataset (rows, columns)
print("=== Dataset Shape ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

# 3. Print the first 5 rows
print("=== First 5 Rows ===")
print(df.head(), "\n")

# 4. Print column names and data types using .info()
print("=== Dataset Info ===")
df.info()
print()

# 5. Print the count of missing values in each column
print("=== Missing Values Count ===")
print(df.isnull().sum(), "\n")

# 6. Print the number of duplicate rows
print("=== Duplicate Rows Count ===")
print(f"Duplicate rows: {df.duplicated().sum()}\n")

# 7. Print the value counts of the Churn column
print("=== Churn Value Counts ===")
print(df['Churn'].value_counts(dropna=False), "\n")

# 8. Print the unique values in the Contract column
print("=== Contract Unique Values ===")
print(df['Contract'].unique())
