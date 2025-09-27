import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# Load the reduced dataset with selected features
df_reduced = pd.read_csv("../data/heart_disease_reduced.csv")

# Separate features (X) and target (y)
X = df_reduced.drop("target", axis=1)
y = df_reduced["target"]

# --- K-Means Clustering ---
print("\n--- K-Means Clustering ---")
# Determine optimal K using the elbow method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init="k-means++", random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), wcss, marker="o", linestyle="--")
plt.title("Elbow Method for Optimal K")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.grid(True)
plt.savefig("../results/kmeans_elbow_method.png")
plt.show()

# Based on the elbow method, let's assume optimal K is 3 (this might need manual inspection of the plot)
# For demonstration, we'll use 3 clusters. User can adjust based on the plot.
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, init="k-means++", random_state=42, n_init=10)
clusters_kmeans = kmeans.fit_predict(X)

df_reduced["kmeans_cluster"] = clusters_kmeans

# Visualize K-Means clusters (using first two features for simplicity, or PCA components if available)
plt.figure(figsize=(10, 8))
sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=clusters_kmeans, palette="viridis", s=100, alpha=0.8)
plt.title(f"K-Means Clustering (K={optimal_k})")
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.legend(title="Cluster")
plt.grid(True)
plt.savefig("../results/kmeans_clusters.png")
plt.show()

# Compare K-Means clusters with actual disease labels (target)
print("\nK-Means Cluster Distribution vs. Actual Target:")
print(pd.crosstab(df_reduced["kmeans_cluster"], df_reduced["target"]))

# --- Hierarchical Clustering ---
print("\n--- Hierarchical Clustering ---")
# Generate the linkage matrix
linked = linkage(X, method="ward")

plt.figure(figsize=(15, 10))
dendrogram(linked, orientation="top", labels=y.tolist(), distance_sort="descending", show_leaf_counts=True)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Sample Index")
plt.ylabel("Distance")
plt.savefig("../results/hierarchical_dendrogram.png")
plt.show()

# Apply Agglomerative Clustering (e.g., 3 clusters, consistent with K-Means example)
hierarchical_cluster = AgglomerativeClustering(n_clusters=optimal_k, metric="euclidean", linkage="ward")
clusters_hierarchical = hierarchical_cluster.fit_predict(X)

df_reduced["hierarchical_cluster"] = clusters_hierarchical

# Visualize Hierarchical clusters
plt.figure(figsize=(10, 8))
sns.scatterplot(x=X.iloc[:, 0], y=X.iloc[:, 1], hue=clusters_hierarchical, palette="viridis", s=100, alpha=0.8)
plt.title(f"Hierarchical Clustering (K={optimal_k})")
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.legend(title="Cluster")
plt.grid(True)
plt.savefig("../results/hierarchical_clusters.png")
plt.show()

# Compare Hierarchical clusters with actual disease labels (target)
print("\nHierarchical Cluster Distribution vs. Actual Target:")
print(pd.crosstab(df_reduced["hierarchical_cluster"], df_reduced["target"]))

# Save the dataset with cluster assignments
df_reduced.to_csv("../data/heart_disease_clustered.csv", index=False)
print("Dataset with cluster assignments saved to ../data/heart_disease_clustered.csv")


