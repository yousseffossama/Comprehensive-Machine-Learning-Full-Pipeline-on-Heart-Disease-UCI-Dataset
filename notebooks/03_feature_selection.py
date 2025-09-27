import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.model_selection import train_test_split

# Load the cleaned dataset
df_cleaned = pd.read_csv("../data/heart_disease_cleaned.csv")

# Separate features (X) and target (y)
X = df_cleaned.drop("target", axis=1)
y = df_cleaned["target"]

# Split data for RFE (RFE needs a model to fit)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 1. Feature Importance using Random Forest
print("\n--- Feature Importance (Random Forest) ---")
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns)
feature_importances_sorted = feature_importances.sort_values(ascending=False)
print(feature_importances_sorted)

plt.figure(figsize=(12, 8))
sns.barplot(x=feature_importances_sorted, y=feature_importances_sorted.index)
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("../results/feature_importance_rf.png")
plt.show()

# 2. Recursive Feature Elimination (RFE)
print("\n--- Recursive Feature Elimination (RFE) ---")
rfe_model = RandomForestClassifier(random_state=42)
rfe = RFE(estimator=rfe_model, n_features_to_select=10) # Select top 10 features
rfe.fit(X_train, y_train)
selected_rfe_features = X.columns[rfe.support_]
print(f"Selected features by RFE: {list(selected_rfe_features)}")

# 3. Chi-Square Test (for non-negative features)
# Filter out negative values if any, as chi2 requires non-negative features
X_chi2 = X.copy()
for col in X_chi2.columns:
    if (X_chi2[col] < 0).any():
        X_chi2[col] = X_chi2[col] - X_chi2[col].min() # Shift to non-negative

print("\n--- Chi-Square Test ---")
chi2_selector = SelectKBest(chi2, k=10) # Select top 10 features
chi2_selector.fit(X_chi2, y)
selected_chi2_features = X.columns[chi2_selector.get_support()]
print(f"Selected features by Chi-Square: {list(selected_chi2_features)}")

# Combine selected features (example: union of RFE and Chi-Square selected features)
# For simplicity, let's take the top N features from Random Forest importance for the final dataset
# You can adjust N based on analysis of feature importance plot or domain knowledge
final_selected_features = feature_importances_sorted.head(10).index.tolist()
print(f"\nFinal selected features for modeling: {final_selected_features}")

# Create the reduced dataset with selected key features
X_selected = df_cleaned[final_selected_features]
df_reduced = pd.concat([X_selected, y], axis=1)
df_reduced.to_csv("../data/heart_disease_reduced.csv", index=False)
print("Reduced dataset with selected features saved to ../data/heart_disease_reduced.csv")


