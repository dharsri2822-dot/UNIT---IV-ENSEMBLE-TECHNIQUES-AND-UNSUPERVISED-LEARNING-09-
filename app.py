import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

# Unsupervised Algorithms
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# Instance-Based & Ensemble Algorithms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    BaggingClassifier,
    AdaBoostClassifier,
    VotingClassifier,
    StackingClassifier,
)

# Page Config
st.set_page_config(page_title="Unit IV Hybrid ML Studio", layout="wide")
st.title("🧠 Unit IV: Unsupervised + Ensemble ML Studio")
st.markdown(
    "**Pipeline:** Unsupervised Clustering (`K-Means` & `GMM/EM`) ➡️ Feature Augmentation ➡️ Supervised Models (`KNN`, `Bagging`, `Boosting`, `Voting`, `Stacking`)"
)

# --- SIDEBAR: DATASET & PARAMETERS ---
st.sidebar.header("1. Dataset Selection")
data_choice = st.sidebar.radio("Choose Data Source:", ["Use Built-in Demo Dataset", "Upload Custom CSV"])

if data_choice == "Upload Custom CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV (Last column must be Target)", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("👈 Please upload a CSV file from the sidebar, or switch to the Built-in Demo Dataset.")
        st.stop()
else:
    X_demo, y_demo = make_classification(
        n_samples=400, n_features=5, n_informative=4, n_redundant=1, random_state=42
    )
    df = pd.DataFrame(X_demo, columns=[f"Feature_{i+1}" for i in range(5)])
    df["Target"] = y_demo

st.subheader("📊 Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

# Hyperparameters in Sidebar
st.sidebar.header("2. Model Hyperparameters")
k_clusters = st.sidebar.slider("K-Means & GMM Clusters (K)", min_value=2, max_value=6, value=3)
k_neighbors = st.sidebar.slider("KNN Neighbors (K)", min_value=1, max_value=15, value=5)
n_estimators = st.sidebar.slider("Ensemble Estimators (Trees)", min_value=10, max_value=100, value=30)

# --- DATA PREPARATION ---
X = df.iloc[:, :-1].select_dtypes(include=[np.number])
y = df.iloc[:, -1]

if X.shape[1] < 2:
    st.error("Dataset must have at least 2 numeric feature columns.")
    st.stop()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# STAGE 1: UNSUPERVISED LEARNING (K-MEANS & GMM)
# ==========================================
st.markdown("---")
st.header("Stage 1: Unsupervised Learning (Feature Engineering)")

# 1. K-Means (Hard Clustering)
kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X_scaled)

# 2. Gaussian Mixture Model using Expectation-Maximization (Soft Clustering)
gmm = GaussianMixture(n_components=k_clusters, random_state=42)
gmm.fit(X_scaled)
gmm_probs = gmm.predict_proba(X_scaled)

col1, col2 = st.columns(2)

with col1:
    st.subheader("K-Means Clustering (Hard Clusters)")
    fig1, ax1 = plt.subplots(figsize=(5, 3.5))
    scatter1 = ax1.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap="viridis", alpha=0.8)
    ax1.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c="red", marker="X", s=150, label="Centroids")
    ax1.set_xlabel(X.columns[0])
    ax1.set_ylabel(X.columns[1])
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.subheader("GMM + EM (Soft Clustering Probabilities)")
    prob_df = pd.DataFrame(gmm_probs, columns=[f"Cluster_{i}_Prob" for i in range(k_clusters)])
    st.write("First 5 rows cluster membership probabilities (via EM algorithm):")
    st.dataframe(prob_df.head().style.format("{:.2%}"), use_container_width=True)

# Augment Original Features with Unsupervised Cluster Info
X_augmented = np.column_stack([X_scaled, kmeans_labels, gmm_probs])

# ==========================================
# STAGE 2: INSTANCE-BASED & ENSEMBLE LEARNING
# ==========================================
st.markdown("---")
st.header("Stage 2: Instance-Based & Ensemble Models Comparison")

X_train, X_test, y_train, y_test = train_test_split(X_augmented, y, test_size=0.25, random_state=42)

# Define Models
knn = KNeighborsClassifier(n_neighbors=k_neighbors)
bagging = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=n_estimators, random_state=42)
boosting = AdaBoostClassifier(n_estimators=n_estimators, random_state=42)

voting = VotingClassifier(
    estimators=[("knn", knn), ("bagging", bagging), ("boosting", boosting)],
    voting="soft",
)

stacking = StackingClassifier(
    estimators=[("knn", knn), ("bagging", bagging), ("boosting", boosting)],
    final_estimator=LogisticRegression(),
)

models = {
    "KNN (Instance-Based)": knn,
    "Bagging (Parallel Ensemble)": bagging,
    "Boosting (Sequential Ensemble)": boosting,
    "Voting (Model Combination)": voting,
    "Stacking (Meta-Learner)": stacking,
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    results.append({"Algorithm": name, "Accuracy (%)": round(acc * 100, 2), "F1-Score": round(f1, 4)})

results_df = pd.DataFrame(results).sort_values(by="Accuracy (%)", ascending=False)

best_algo = results_df.iloc[0]["Algorithm"]
best_acc = results_df.iloc[0]["Accuracy (%)"]
st.success(f"🏆 **Best Performing Model:** {best_algo} with **{best_acc}% Accuracy**")

col3, col4 = st.columns([1.2, 1])

with col3:
    st.subheader("Performance Metrics Table")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

with col4:
    st.subheader("Accuracy Comparison")
    fig2, ax2 = plt.subplots(figsize=(5, 3.5))
    ax2.barh(results_df["Algorithm"], results_df["Accuracy (%)"], color="#4CAF50")
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Accuracy (%)")
    ax2.invert_yaxis()
    st.pyplot(fig2)
