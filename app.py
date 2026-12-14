import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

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
st.set_page_config(page_title="Unit IV Multi-Input ML Studio", layout="wide")
st.title("🧠 Unit IV: Multi-Input Hybrid ML Studio")
st.markdown(
    "Run **Unsupervised (`K-Means`, `GMM + EM`)** & **Ensemble (`KNN`, `Bagging`, `Boosting`, `Voting`, `Stacking`)** on **Dataset, Live Numerical, and Image** inputs!"
)

# --- SIDEBAR: HYPERPARAMETERS ---
st.sidebar.header("⚙️ Unit IV Hyperparameters")
k_clusters = st.sidebar.slider("K-Means & GMM Clusters (K)", 2, 6, 3)
k_neighbors = st.sidebar.slider("KNN Neighbors (K)", 1, 15, 5)
n_estimators = st.sidebar.slider("Ensemble Estimators (Trees)", 10, 100, 30)

# --- TABS FOR 3 INPUT MODES ---
tab1, tab2, tab3 = st.tabs([
    "📂 1. Dataset (CSV / Demo)",
    "🔢 2. Live Numerical Input",
    "🖼️ 3. Image Input (Segmentation + Classification)"
])

# Helper function to run full Unit IV Pipeline
def run_unit4_pipeline(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Stage 1: Unsupervised Learning
    kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(X_scaled)

    gmm = GaussianMixture(n_components=k_clusters, random_state=42)
    gmm.fit(X_scaled)
    gmm_probs = gmm.predict_proba(X_scaled)

    # Augment Features
    X_aug = np.column_stack([X_scaled, kmeans_labels, gmm_probs])
    X_train, X_test, y_train, y_test = train_test_split(X_aug, y, test_size=0.25, random_state=42)

    # Stage 2: Instance-Based & Ensemble Models
    knn = KNeighborsClassifier(n_neighbors=k_neighbors)
    bagging = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=n_estimators, random_state=42)
    boosting = AdaBoostClassifier(n_estimators=n_estimators, random_state=42)
    voting = VotingClassifier(estimators=[("knn", knn), ("bagging", bagging), ("boosting", boosting)], voting="soft")
    stacking = StackingClassifier(estimators=[("knn", knn), ("bagging", bagging), ("boosting", boosting)], final_estimator=LogisticRegression())

    models = {
        "KNN": knn,
        "Bagging": bagging,
        "Boosting": boosting,
        "Voting": voting,
        "Stacking": stacking,
    }

    results = []
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="weighted")
        results.append({"Algorithm": name, "Accuracy (%)": round(acc * 100, 2), "F1-Score": round(f1, 4)})
        trained_models[name] = model

    results_df = pd.DataFrame(results).sort_values(by="Accuracy (%)", ascending=False)
    return scaler, kmeans, gmm, trained_models, results_df, X_scaled, kmeans_labels, gmm_probs

# ==============================================================================
# TAB 1: DATASET INPUT (CSV OR DEMO)
# ==============================================================================
with tab1:
    st.subheader("📂 Batch Dataset Analysis")
    source = st.radio("Select Dataset:", ["Built-in Demo Dataset", "Upload Custom CSV"], horizontal=True)

    if source == "Upload Custom CSV":
        file = st.file_uploader("Upload CSV (Last column = Target class)", type=["csv"])
        if file:
            df = pd.read_csv(file)
        else:
            st.info("Upload a CSV file to run the pipeline.")
            st.stop()
    else:
        X_demo, y_demo = make_classification(n_samples=400, n_features=4, n_informative=3, n_redundant=1, random_state=42)
        df = pd.DataFrame(X_demo, columns=["Feature_1", "Feature_2", "Feature_3", "Feature_4"])
        df["Target"] = y_demo

    st.dataframe(df.head(5), use_container_width=True)

    X_data = df.iloc[:, :-1].select_dtypes(include=[np.number])
    y_data = df.iloc[:, -1]

    scaler, kmeans, gmm, trained_models, results_df, X_scaled, kmeans_labels, gmm_probs = run_unit4_pipeline(X_data, y_data)

    # Save to session state so Tab 2 (Live Input) can use the trained models!
    st.session_state["pipeline"] = (scaler, kmeans, gmm, trained_models, list(X_data.columns))

    st.success(f"🏆 **Best Model:** {results_df.iloc[0]['Algorithm']} ({results_df.iloc[0]['Accuracy (%)']}% Accuracy)")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Stage 1: K-Means Clusters & GMM Probabilities")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap="viridis", alpha=0.8)
        ax.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c="red", marker="X", s=150, label="Centroids")
        ax.set_xlabel(X_data.columns[0])
        ax.set_ylabel(X_data.columns[1])
        ax.legend()
        st.pyplot(fig)

    with c2:
        st.markdown("#### Stage 2: Ensemble & KNN Comparison")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: LIVE NUMERICAL INPUT
# ==============================================================================
with tab2:
    st.subheader("🔢 Live Single-Record Numerical Prediction")
    st.markdown("Enter live numerical values below to see **Unsupervised Cluster assignment** + **All 5 Ensemble/KNN Predictions** in real time:")

    scaler, kmeans, gmm, trained_models, feature_names = st.session_state["pipeline"]

    cols = st.columns(len(feature_names))
    live_inputs = []
    for i, col_name in enumerate(feature_names):
        val = cols[i].number_input(f"{col_name}", value=0.0, step=0.1, format="%.2f")
        live_inputs.append(val)

    if st.button("🚀 Predict Live Output", type="primary"):
        input_arr = np.array([live_inputs])
        input_scaled = scaler.transform(input_arr)

        # Stage 1 Output for Live Input
        cluster_id = kmeans.predict(input_scaled)[0]
        cluster_probs = gmm.predict_proba(input_scaled)[0]

        st.info(f"📌 **Stage 1 (Unsupervised):** Assigned to **K-Means Cluster {cluster_id}** | **GMM Probabilities:** {[round(p*100, 1) for p in cluster_probs]}%")

        # Augment input & get Stage 2 Predictions
        input_aug = np.column_stack([input_scaled, [cluster_id], [cluster_probs]])
        live_preds = []
        for name, model in trained_models.items():
            pred = model.predict(input_aug)[0]
            live_preds.append({"Algorithm": name, "Predicted Class": pred})

        st.markdown("#### 🎯 Stage 2: Predictions Across All Unit IV Models")
        st.table(pd.DataFrame(live_preds))

# ==============================================================================
# TAB 3: IMAGE INPUT (UNSUPERVISED SEGMENTATION + ENSEMBLE PIXEL CLASSIFICATION)
# ==============================================================================
with tab3:
    st.subheader("🖼️ Image Input: Unsupervised Segmentation & Ensemble Classification")
    st.markdown("Upload any image! **K-Means & GMM (EM)** will segment the image into clusters, and **KNN + Ensemble models** will classify pixel regions.")

    img_file = st.file_uploader("Upload an Image (JPG, PNG)", type=["jpg", "jpeg", "png"])

    if img_file is not None:
        img = Image.open(img_file).convert("RGB")
        # Resize for fast real-time processing on Streamlit Cloud
        img_small = img.resize((120, 120))
        img_np = np.array(img_small)
        h, w, c = img_np.shape
        pixels = img_np.reshape(-1, 3)

        # Stage 1: Unsupervised Image Segmentation (K-Means & GMM)
        km_img = KMeans(n_clusters=k_clusters, random_state=42, n_init=5)
        km_labels = km_img.fit_predict(pixels)
        segmented_km = km_img.cluster_centers_[km_labels].reshape(h, w, 3).astype(np.uint8)

        gmm_img = GaussianMixture(n_components=k_clusters, random_state=42)
        gmm_labels = gmm_img.fit_predict(pixels)
        segmented_gmm = gmm_img.means_[gmm_labels].reshape(h, w, 3).astype(np.uint8)

        col_img1, col_img2, col_img3 = st.columns(3)
        col_img1.image(img_small, caption="Original Image", use_container_width=True)
        col_img2.image(segmented_km, caption=f"K-Means Segmented (K={k_clusters})", use_container_width=True)
        col_img3.image(segmented_gmm, caption=f"GMM + EM Segmented (K={k_clusters})", use_container_width=True)

        # Stage 2: Train KNN & Ensembles on Sampled Pixels (to predict cluster regions)
        st.markdown("#### 📊 Stage 2: Ensemble & KNN Pixel-Region Classification Accuracy")
        sample_idx = np.random.choice(len(pixels), size=min(1000, len(pixels)), replace=False)
        X_pix = pixels[sample_idx]
        y_pix = km_labels[sample_idx]

        X_tr, X_te, y_tr, y_te = train_test_split(X_pix, y_pix, test_size=0.25, random_state=42)

        knn_i = KNeighborsClassifier(n_neighbors=k_neighbors)
        bag_i = BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=15, random_state=42)
        bst_i = AdaBoostClassifier(n_estimators=15, random_state=42)
        vot_i = VotingClassifier([("knn", knn_i), ("bag", bag_i), ("bst", bst_i)], voting="soft")
        stk_i = StackingClassifier([("knn", knn_i), ("bag", bag_i), ("bst", bst_i)], final_estimator=LogisticRegression())

        img_results = []
