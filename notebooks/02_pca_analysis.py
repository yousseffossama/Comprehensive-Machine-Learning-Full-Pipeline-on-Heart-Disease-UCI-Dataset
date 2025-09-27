import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load the cleaned dataset
df_cleaned = pd.read_csv("../data/heart_disease_cleaned.csv")

# Separate features (X) and target (y)
X = df_cleaned.drop("target", axis=1)
y = df_cleaned["target"]

# Standardize the features before applying PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Determine the optimal number of principal components using the explained variance ratio
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_explained_variance = np.cumsum(explained_variance_ratio)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cumulative_explained_variance) + 1), cumulative_explained_variance, marker="o", linestyle="--")
plt.title("Cumulative Explained Variance by Principal Components")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.grid(True)
plt.savefig("../results/cumulative_explained_variance.png")
plt.show()

# Visualize PCA results (first two principal components)
plt.figure(figsize=(10, 8))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis", edgecolor="k", s=50)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Heart Disease Dataset (First Two Components)")
plt.colorbar(label="Target (Heart Disease)")
plt.grid(True)
plt.savefig("../results/pca_scatter_plot.png")
plt.show()

# Save the PCA-transformed dataset
X_pca_df = pd.DataFrame(X_pca)
X_pca_df["target"] = y
X_pca_df.to_csv("../data/heart_disease_pca.csv", index=False)
print("PCA-transformed dataset saved to ../data/heart_disease_pca.csv")


