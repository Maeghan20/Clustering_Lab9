# Viva Preparation + Self-Learning Extension

## Core viva questions

**1. What is clustering?**  
Clustering is an unsupervised learning task that groups observations so that observations within a cluster are more similar to one another than to observations in other clusters.

**2. Why is scaling important for K-Means?**  
K-Means uses Euclidean distance. Features with large numeric ranges can dominate the distance calculation. `StandardScaler` transforms each feature to approximately zero mean and unit variance so that scales are more comparable.

**3. What is clustering tendency?**  
Clustering tendency asks whether the data appears to contain non-random group structure before applying a clustering algorithm. Hopkins is one statistical measure used for this purpose.

**4. How is Hopkins interpreted?**  
The statistic is commonly between 0 and 1. Values near 0.5 are consistent with spatial randomness; values substantially above 0.5 suggest a tendency to cluster. Results depend on sampling, distance definition and data distribution, so it is evidence rather than proof.

**5. What does WCSS measure?**  
Within-Cluster Sum of Squares is the sum of squared distances from observations to their assigned cluster centroid. It cannot increase when K increases, so the elbow method looks for a point after which the improvement becomes smaller.

**6. What does the silhouette score measure?**  
For each sample, it compares its average distance to its own cluster (`a`) with its average distance to the nearest other cluster (`b`). The score is `(b-a)/max(a,b)`. It ranges from -1 to 1; larger values generally indicate better-separated clusters.

**7. What is the Davies-Bouldin Index?**  
It compares within-cluster scatter with separation between cluster centres. Lower values generally indicate compact, well-separated clusters.

**8. What is the Calinski-Harabasz Index?**  
It compares between-cluster dispersion with within-cluster dispersion, adjusted for degrees of freedom. Higher values generally indicate better-defined clusters.

**9. Why use PCA for visualisation?**  
PCA projects high-dimensional data into a smaller number of components while retaining as much variance as possible. It allows a 2D plot of 13-dimensional data, but some information is lost.

**10. Why are the wine target labels not used?**  
The task is unsupervised clustering. Using known labels to fit or select clusters would leak external class information into an unsupervised analysis. Labels are deliberately excluded from the clustering workflow.

**11. Why can metrics disagree?**  
They measure different properties and respond differently to cluster shape, density, size and separation. K-Means also assumes roughly spherical clusters and uses Euclidean distance.

**12. Does the best internal score prove the best real-world segmentation?**  
No. Internal scores assess geometric structure, not business or scientific usefulness. Domain knowledge and external validation are needed.

## Meaningful self-learning extension included

### Extension: stability analysis across random initialisations
The app and notebook allow repeated K-Means runs using a fixed candidate K and multiple random seeds (via `n_init`). K-Means can converge to different local solutions depending on initial centroids. A high `n_init` reduces this risk. Compare the best inertia and silhouette across runs rather than trusting one random initialisation.

### Further extension to explain in viva
A useful next step is **cluster stability under resampling**: repeatedly sample a large fraction of rows, refit the clustering model, and compare assignments on common observations using Adjusted Rand Index (ARI). This is a stronger robustness check, although it is not a replacement for domain validation.

### Optional code for further self-learning
```python
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
import numpy as np

rng = np.random.default_rng(42)
sample_a = rng.choice(len(X_scaled), size=int(0.8 * len(X_scaled)), replace=False)
sample_b = rng.choice(len(X_scaled), size=int(0.8 * len(X_scaled)), replace=False)

model_a = KMeans(n_clusters=3, random_state=10, n_init=20).fit(X_scaled[sample_a])
model_b = KMeans(n_clusters=3, random_state=20, n_init=20).fit(X_scaled[sample_b])

common = np.intersect1d(sample_a, sample_b)
labels_a = model_a.predict(X_scaled[common])
labels_b = model_b.predict(X_scaled[common])
print("ARI on overlapping observations:", adjusted_rand_score(labels_a, labels_b))
```
ARI is an external agreement measure between two partitions (it does not require true class labels). A value near 1 indicates strong agreement; values near 0 indicate agreement similar to chance.

## Quick metric direction table

| Method | Preferred result | What it evaluates |
|---|---:|---|
| Hopkins statistic | Clearly above 0.5 | Tendency to cluster |
| WCSS / inertia | Lower, but always falls as K rises | Compactness |
| Silhouette | Higher; range -1 to 1 | Cohesion and separation |
| Davies-Bouldin | Lower | Within-cluster scatter vs separation |
| Calinski-Harabasz | Higher | Between- vs within-cluster dispersion |
| ARI stability extension | Higher; up to 1 | Agreement across repeated fits |
