import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split

# Load the dataset
# The dataset does not have a header, so we need to define column names
# Missing values are represented by "?"
column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
df = pd.read_csv('../data/heart_disease.csv', names=column_names, na_values='?')
print(df.head())

# Handle missing values
print("Missing values before imputation:\n", df.isnull().sum())
# For simplicity, we will fill missing numerical values with the mean and categorical with mode
# 'ca' and 'thal' are treated as categorical here as per UCI documentation, though they contain numerical values
for col in ['ca', 'thal']:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].mean())
print("Missing values after imputation:\n", df.isnull().sum())

# Perform data encoding (one-hot encoding for categorical variables)
# Identify categorical columns (excluding 'target')
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
print(df_encoded.head())

# Standardize numerical features
# Identify numerical columns (excluding encoded categorical and target)
numerical_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
scaler = MinMaxScaler() # Using MinMaxScaler as an example
df_encoded[numerical_cols] = scaler.fit_transform(df_encoded[numerical_cols])
print(df_encoded.head())

# Conduct Exploratory Data Analysis (EDA)
# Histograms for numerical features
df_encoded[numerical_cols].hist(bins=15, figsize=(15, 10))
plt.suptitle('Histograms of Numerical Features')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('../results/histograms.png')
plt.show()

# Correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(df_encoded.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig('../results/correlation_heatmap.png')
plt.show()

# Boxplots for numerical features vs target
for col in numerical_cols:
    plt.figure(figsize=(8, 6))
    sns.boxplot(x='target', y=col, data=df_encoded)
    plt.title(f'Boxplot of {col} vs Target')
    plt.savefig(f'../results/boxplot_{col}.png')
    plt.show()

# Save the cleaned dataset
df_encoded.to_csv('../data/heart_disease_cleaned.csv', index=False)
print("Cleaned dataset saved to ../data/heart_disease_cleaned.csv")


