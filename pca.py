import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

data = pd.read_csv("pca_dataset.csv")

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

pca = PCA()
pca.fit(scaled_data)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o')
plt.title("Scree Plot: Explained Variance Ratio per Component")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', color='green')
plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.grid(True)
plt.show()

for i, total_var in enumerate(cumulative_variance):
    if total_var >= 0.90:
        print(f"Minimum components to retain at least 90% variance: {i + 1}")
        break

print("\nExplained Variance Ratio per Component:")
for i, var in enumerate(explained_variance):
    print(f"Component {i + 1}: {var:.4f}")
