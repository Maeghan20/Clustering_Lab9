import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="Cluster Quality Lab", page_icon="🧪", layout="wide")

st.title("Cluster Quality Lab")
st.caption("MAI511-2 · Advanced Machine Learning · Lab Exercise 9")
st.markdown("Explore clustering tendency, compare candidate K values, and inspect K-Means cluster profiles.")

@st.cache_data
def load_data():
    dataset = load_wine(as_frame=True)
    return dataset.data.copy()

def hopkins_statistic(data, sampling_fraction=0.1, random_state=42):
    data = np.asarray(data)
    n, d = data.shape
    m = max(1, int(sampling_fraction * n))
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, size=m, replace=False)
    real_points = data[idx]
    random_points = rng.uniform(data.min(axis=0), data.max(axis=0), size=(m, d))
    nn_real = NearestNeighbors(n_neighbors=2).fit(data)
    real_d = nn_real.kneighbors(real_points)[0][:, 1]
    nn_random = NearestNeighbors(n_neighbors=1).fit(data)
    random_d = nn_random.kneighbors(random_points)[0][:, 0]
    return np.sum(random_d**2) / (np.sum(random_d**2) + np.sum(real_d**2))

raw = load_data()
st.sidebar.header("Experiment settings")
k_min, k_max = st.sidebar.slider("Candidate K range", 2, 12, (2, 10))
selected_k = st.sidebar.slider("K for cluster visualisation", k_min, k_max, min(3, k_max))
random_state = st.sidebar.number_input("Random seed", min_value=0, max_value=9999, value=42)
n_init = st.sidebar.slider("K-Means initialisations (n_init)", 5, 50, 20, step=5)

st.subheader("1. Dataset overview")
c1, c2, c3 = st.columns(3)
c1.metric("Observations", raw.shape[0])
c2.metric("Numerical features", raw.shape[1])
c3.metric("Missing values", int(raw.isna().sum().sum()))
with st.expander("Preview and descriptive statistics"):
    st.dataframe(raw.head(), use_container_width=True)
    st.dataframe(raw.describe().T, use_container_width=True)

# Explicit preprocessing
X = raw.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns)
X_scaled = StandardScaler().fit_transform(X)

st.subheader("2. Clustering tendency")
hopkins = hopkins_statistic(X_scaled, random_state=int(random_state))
h1, h2 = st.columns(2)
h1.metric("Hopkins statistic", f"{hopkins:.3f}")
if hopkins > 0.75:
    interpretation = "Strong evidence of clustering tendency."
elif hopkins > 0.60:
    interpretation = "Some evidence of clustering tendency."
elif hopkins >= 0.40:
    interpretation = "Close to spatial randomness; clustering tendency is not strong."
else:
    interpretation = "Possible regular spacing rather than cluster structure."
h2.info(interpretation)
st.caption("Hopkins is an indicator, not proof. Its value depends on sampling and distance behaviour.")

st.subheader("3. Compare candidate numbers of clusters")
ks = list(range(k_min, k_max + 1))
rows = []
for k in ks:
    km = KMeans(n_clusters=k, random_state=int(random_state), n_init=int(n_init))
    labels = km.fit_predict(X_scaled)
    rows.append({
        "K": k,
        "WCSS": km.inertia_,
        "Silhouette": silhouette_score(X_scaled, labels),
        "Davies-Bouldin": davies_bouldin_score(X_scaled, labels),
        "Calinski-Harabasz": calinski_harabasz_score(X_scaled, labels)
    })
scores = pd.DataFrame(rows)
st.dataframe(scores.round(4), use_container_width=True)

left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(scores["K"], scores["WCSS"], marker="o")
    ax.set_title("Elbow method (WCSS)")
    ax.set_xlabel("K")
    ax.set_ylabel("WCSS")
    ax.grid(alpha=.25)
    st.pyplot(fig)
with right:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(scores["K"], scores["Silhouette"], marker="o")
    ax.set_title("Silhouette by K")
    ax.set_xlabel("K")
    ax.set_ylabel("Silhouette")
    ax.grid(alpha=.25)
    st.pyplot(fig)

best_sil_k = int(scores.loc[scores["Silhouette"].idxmax(), "K"])
st.write(f"Highest silhouette within the selected range: **K = {best_sil_k}**. Review the other metrics and elbow shape before deciding.")

st.subheader("4. Inspect selected K")
model = KMeans(n_clusters=int(selected_k), random_state=int(random_state), n_init=int(n_init))
labels = model.fit_predict(X_scaled)
sil = silhouette_score(X_scaled, labels)
dbi = davies_bouldin_score(X_scaled, labels)
ch = calinski_harabasz_score(X_scaled, labels)

m1, m2, m3 = st.columns(3)
m1.metric("Silhouette (higher)", f"{sil:.3f}")
m2.metric("Davies-Bouldin (lower)", f"{dbi:.3f}")
m3.metric("Calinski-Harabasz (higher)", f"{ch:.1f}")

pca = PCA(n_components=2, random_state=int(random_state))
coords = pca.fit_transform(X_scaled)
plot_df = pd.DataFrame({"PC1": coords[:, 0], "PC2": coords[:, 1], "Cluster": labels.astype(str)})
fig, ax = plt.subplots(figsize=(8, 5))
for cluster in sorted(plot_df["Cluster"].unique(), key=int):
    part = plot_df[plot_df["Cluster"] == cluster]
    ax.scatter(part["PC1"], part["PC2"], label=f"Cluster {cluster}", alpha=.8)
ax.set_title(f"PCA projection of K-Means clusters (K={selected_k})")
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.legend()
ax.grid(alpha=.2)
st.pyplot(fig)
st.caption(f"First two principal components explain {pca.explained_variance_ratio_.sum()*100:.1f}% of total variance.")

st.subheader("5. Cluster profiles")
profile = X.copy()
profile["Cluster"] = labels
st.dataframe(profile.groupby("Cluster").mean().T.round(2), use_container_width=True)
st.dataframe(pd.Series(labels).value_counts().sort_index().rename("Observations").to_frame(), use_container_width=True)

st.subheader("6. Interpretation and limitations")
st.markdown("""
- **Silhouette:** higher is generally better; ranges from -1 to 1.
- **Davies-Bouldin:** lower is generally better; compares within-cluster scatter with cluster separation.
- **Calinski-Harabasz:** higher is generally better; compares between- and within-cluster dispersion.
- These internal metrics measure geometric structure, not real-world usefulness.
- K-Means favours compact, roughly spherical clusters and can be sensitive to outliers and initialisation.
- PCA is a 2D projection of 13 dimensions, so some information is lost.
""")

csv = scores.to_csv(index=False).encode("utf-8")
st.download_button("Download metric comparison (CSV)", csv, "clustering_metric_comparison.csv", "text/csv")
st.success("Experiment complete. Use the metric table, plots and cluster profiles together when justifying K.")
