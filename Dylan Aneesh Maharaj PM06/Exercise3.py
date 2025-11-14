import pandas as pd
import matplotlib.pyplot as plt

# Load Titanic dataset
df = pd.read_csv('train_and_test2.csv')

# Check missing values
print(df.isnull().sum())

# Handle missing values (avoid chained assignment warning)
df['Age'] = df['Age'].fillna(df['Age'].median())

# Drop 'Cabin' column safely (ignore if not present)
df.drop(columns=['Cabin'], inplace=True, errors='ignore')

# Remove duplicates
df.drop_duplicates(inplace=True)

# Detect outliers using boxplot
plt.boxplot(df['Fare'])
plt.title("Fare Outlier Detection")
plt.show()

# Optional: Handle outliers using IQR method
q1 = df['Fare'].quantile(0.25)
q3 = df['Fare'].quantile(0.75)
iqr = q3 - q1
upper = q3 + 1.5 * iqr
lower = q1 - 1.5 * iqr
df['Fare'] = df['Fare'].clip(lower, upper)

# Fix data types
if 'Survived' in df.columns:
    df['Survived'] = df['Survived'].astype('category')

if 'Pclass' in df.columns:
    df['Pclass'] = df['Pclass'].astype('category')

# Save cleaned dataset
df.to_csv('titanic_clean.csv', index=False)
print("✅ Titanic dataset cleaned and saved.")