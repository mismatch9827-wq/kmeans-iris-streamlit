"""Streamlit app for visualizing K-Means clustering on Iris."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from data.load_data import FEATURE_COLUMNS, load_iris_dataframe
from models.kmeans import KMeansScratch
from utils.preprocessing import standardize_features


st.set_page_config(page_title="K-Means Iris Visualizer", layout="wide")
st.title("K-Means Clustering from Scratch on Iris Dataset")


df = load_iris_dataframe()

st.sidebar.header("Model Controls")
n_clusters = st.sidebar.slider("Number of clusters", min_value=2, max_value=6, value=3)
max_iter = st.sidebar.slider("Max iterations", min_value=10, max_value=500, value=100, step=10)
tol = st.sidebar.number_input("Tolerance", value=1e-4, format="%.5f")
random_state = st.sidebar.number_input("Random state", min_value=0, value=42, step=1)

X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
X_scaled, _, _ = standardize_features(X)

model = KMeansScratch(
    n_clusters=n_clusters,
    max_iter=max_iter,
    tol=float(tol),
    random_state=int(random_state),
)
labels = model.fit_predict(X_scaled)

st.subheader("Cluster Assignments")
result_df = df.copy()
result_df["cluster"] = labels
st.dataframe(result_df.head(15), use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Feature Scatter Plot")
    x_feature = st.selectbox("X-axis feature", FEATURE_COLUMNS, index=0)
    y_feature = st.selectbox("Y-axis feature", FEATURE_COLUMNS, index=2)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        result_df[x_feature],
        result_df[y_feature],
        c=labels,
        cmap="viridis",
        alpha=0.8,
    )
    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature)
    ax.set_title("Clusters on Iris")
    plt.colorbar(scatter, ax=ax, label="Cluster")
    st.pyplot(fig)

with col2:
    st.subheader("Model Metrics")
    st.metric("Inertia", f"{model.inertia_:.4f}" if model.inertia_ is not None else "N/A")
    counts = result_df["cluster"].value_counts().sort_index()
    st.write("Cluster sizes")
    st.bar_chart(counts)

st.caption("Implementation uses a manual NumPy-based K-Means (no sklearn KMeans).")
