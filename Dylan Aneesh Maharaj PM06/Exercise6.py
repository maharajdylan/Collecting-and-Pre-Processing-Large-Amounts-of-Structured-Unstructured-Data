import pandas as pd

# --- 1. Load the dataset safely with correct encoding ---
try:
    # Most Excel CSVs on Windows use this encoding
    df = pd.read_csv("Sample - Superstore.csv", encoding="windows-1252")
except UnicodeDecodeError:
    # Fallback in case of a different encoding
    df = pd.read_csv("Sample - Superstore.csv", encoding="ISO-8859-1")

# --- 2. Display first few rows to confirm successful load ---
print("✅ Dataset loaded successfully:")
print(df.head())
print("\n--- Columns in dataset ---")
print(df.columns)

# --- 3. Group by Region and sum Sales ---
if 'Region' in df.columns and 'Sales' in df.columns:
    region_sales = df.groupby('Region')['Sales'].sum().reset_index()
    region_sales = region_sales.sort_values(by='Sales', ascending=False)
    
    print("\n--- Total Sales by Region ---")
    print(region_sales)
else:
    print("\n⚠️ Columns 'Region' or 'Sales' not found in dataset.")
