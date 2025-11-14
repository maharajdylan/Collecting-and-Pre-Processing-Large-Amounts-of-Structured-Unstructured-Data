import pandas as pd
import numpy as np
import time

# 1. Load dataset into Pandas
from sklearn.datasets import load_iris

iris_data = load_iris()
df = pd.DataFrame(
    data = iris_data.data,
    columns = iris_data.feature_names
)
df['species'] = [iris_data.target_names[i] for i in iris_data.target]
df.rename(columns={
    'sepal length (cm)': 'sepal_length',
    'sepal width (cm)': 'sepal_width',
    'petal length (cm)': 'petal_length',
    'petal width (cm)': 'petal_width'
}, inplace=True)

print("Dataset loaded successfully!\n")
print(df.head())

# -------------------------------------------------------------
# 2. Calculate statistics for sepal length
# -------------------------------------------------------------
mean_sepal = df['sepal_length'].mean()
median_sepal = df['sepal_length'].median()
variance_sepal = df['sepal_length'].var()

print("\n=== Sepal Length Statistics ===")
print(f"Mean: {mean_sepal:.3f}")
print(f"Median: {median_sepal:.3f}")
print(f"Variance: {variance_sepal:.3f}")

# Normalize petal_length between 0–1
df['petal_length_normalized'] = (df['petal_length'] - df['petal_length'].min()) / (df['petal_length'].max() - df['petal_length'].min())
print("\nNormalized 'petal_length' added as new column.")

# -------------------------------------------------------------
# 3. From Scratch Implementations
# -------------------------------------------------------------

# --- Linear Search (find all rows where species = "setosa") ---
def linear_search_species(dataframe, target_species):
    result = []
    for i in range(len(dataframe)):
        if dataframe.iloc[i]['species'] == target_species:
            result.append(dataframe.iloc[i])
    return pd.DataFrame(result)

start_time = time.time()
setosa_rows_custom = linear_search_species(df, "setosa")
custom_search_time = time.time() - start_time
print(f"\nCustom Linear Search found {len(setosa_rows_custom)} rows in {custom_search_time:.6f} seconds.")

# --- Compare with Pandas query ---
start_time = time.time()
setosa_rows_pandas = df.query("species == 'setosa'")
pandas_search_time = time.time() - start_time
print(f"Pandas .query() found {len(setosa_rows_pandas)} rows in {pandas_search_time:.6f} seconds.")

# --- Bubble Sort by sepal_length ---
def bubble_sort_by_sepal_length(dataframe):
    df_copy = dataframe.copy().values.tolist()
    n = len(df_copy)
    for i in range(n):
        for j in range(0, n - i - 1):
            if df_copy[j][0] > df_copy[j + 1][0]:  # sepal_length is first column
                df_copy[j], df_copy[j + 1] = df_copy[j + 1], df_copy[j]
    sorted_df = pd.DataFrame(df_copy, columns=dataframe.columns)
    return sorted_df

start_time = time.time()
sorted_custom = bubble_sort_by_sepal_length(df[['sepal_length','sepal_width','petal_length','petal_width','species']])
custom_sort_time = time.time() - start_time
print(f"\nCustom Bubble Sort completed in {custom_sort_time:.6f} seconds.")

# --- Compare with Pandas sort_values() ---
start_time = time.time()
sorted_pandas = df.sort_values(by='sepal_length')
pandas_sort_time = time.time() - start_time
print(f"Pandas sort_values() completed in {pandas_sort_time:.6f} seconds.")

# -------------------------------------------------------------
# 4. Summary of Comparisons
# -------------------------------------------------------------
print("\n=== Performance Comparison ===")
print(f"Linear Search (custom): {custom_search_time:.6f} s")
print(f"Pandas .query():        {pandas_search_time:.6f} s")
print(f"Bubble Sort (custom):   {custom_sort_time:.6f} s")
print(f"Pandas sort_values():   {pandas_sort_time:.6f} s")
