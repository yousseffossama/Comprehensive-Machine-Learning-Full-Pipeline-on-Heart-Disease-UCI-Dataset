import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

# Load the reduced dataset with selected features
df_reduced = pd.read_csv("../data/heart_disease_reduced.csv")

# Separate features (X) and target (y)
X = df_reduced.drop("target", axis=1)
y = df_reduced["target"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Hyperparameter Tuning for Logistic Regression (GridSearchCV) ---
print("\n--- Hyperparameter Tuning for Logistic Regression (GridSearchCV) ---")
param_grid_lr = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "solver": ["liblinear", "lbfgs"]
}

logistic_regression_model = LogisticRegression(max_iter=1000, random_state=42)
grid_search_lr = GridSearchCV(logistic_regression_model, param_grid_lr, cv=5, scoring="accuracy", n_jobs=-1)
grid_search_lr.fit(X_train, y_train)

print(f"Best parameters for Logistic Regression: {grid_search_lr.best_params_}")
print(f"Best cross-validation accuracy for Logistic Regression: {grid_search_lr.best_score_:.4f}")

best_lr_model = grid_search_lr.best_estimator_
y_pred_lr = best_lr_model.predict(X_test)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
print(f"Test accuracy of optimized Logistic Regression: {accuracy_lr:.4f}")

# --- Hyperparameter Tuning for Random Forest (RandomizedSearchCV) ---
print("\n--- Hyperparameter Tuning for Random Forest (RandomizedSearchCV) ---")
param_dist_rf = {
    "n_estimators": [100, 200, 300, 400, 500],
    "max_features": ["auto", "sqrt", "log2"],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "bootstrap": [True, False]
}

random_forest_model = RandomForestClassifier(random_state=42)
random_search_rf = RandomizedSearchCV(random_forest_model, param_distributions=param_dist_rf, n_iter=10, cv=5, scoring="accuracy", random_state=42, n_jobs=-1)
random_search_rf.fit(X_train, y_train)

print(f"Best parameters for Random Forest: {random_search_rf.best_params_}")
print(f"Best cross-validation accuracy for Random Forest: {random_search_rf.best_score_:.4f}")

best_rf_model = random_search_rf.best_estimator_
y_pred_rf = best_rf_model.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"Test accuracy of optimized Random Forest: {accuracy_rf:.4f}")

# Save the best performing model (e.g., Random Forest as it often performs well)
# You might choose based on your evaluation metrics from the previous step
joblib.dump(best_rf_model, "../models/final_model.pkl")
print("Best Random Forest model saved to ../models/final_model.pkl")


