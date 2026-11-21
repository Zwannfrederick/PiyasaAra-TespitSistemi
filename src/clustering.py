"""Kümeleme: fiyat + araç özelliklerinden doğal fiyat segmentleri (KMeans)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from . import config as C
from .data import build_preprocessor


def scaled_matrix(df):
    """Fiyat + sayısal özellikler; impute + (fiyat ve km için log) + standart ölçekleme:
    KMeans Öklid uzaklığı kullanır; ölçeklenmezse fiyat (10^5–10^7) ve km (10^5) seats (10^0) değerlerini ezer.
    Gözetimsiz görevde test kümesi yoktur; ölçekleyici tüm araçlarda fit edilir."""
    num = [c for c in C.CLUSTER_FEATURES if c not in C.CLUSTER_LOG_FEATURES]
    return build_preprocessor(num=num, log=C.CLUSTER_LOG_FEATURES, cat=[]).fit_transform(df)


def evaluate_k(X, ks=range(2, 9)):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_, random_state=C.SEED)})
    return pd.DataFrame(rows).round(4)


def fit_kmeans(X, df, k):
    """KMeans etiketleri keyfi sıradadır; kümeleri medyan fiyata göre 0 (en ucuz) .. k-1 (en pahalı) sıralarız."""
    labels = KMeans(n_clusters=k, n_init=10, random_state=C.SEED).fit_predict(X)
    order = df.groupby(labels)[C.TARGET_REG].median().sort_values().index
    return pd.Series(labels, index=df.index).map({old: new for new, old in enumerate(order)})


def profile(df, labels):
    """Küme profilleri: kümelemeye giren özellikler + yorum için kategorik oranlar."""
    g = df.assign(cluster=labels).groupby("cluster")
    prof = pd.DataFrame({
        "n": g.size(), "pct": (g.size() / len(df) * 100).round(1),
        "median_price": g[C.TARGET_REG].median(),
        "price_p10": g[C.TARGET_REG].quantile(0.10), "price_p90": g[C.TARGET_REG].quantile(0.90),
        "median_age": g["vehicle_age"].median(), "median_km": g["km_driven"].median(),
        "median_engine_cc": g["engine"].median(), "median_power_bhp": g["max_power"].median(),
        "median_mileage": g["mileage"].median(), "median_seats": g["seats"].median(),
        "pct_automatic": (g["transmission"].apply(lambda s: (s == "Automatic").mean()) * 100).round(1),
        "pct_diesel": (g["fuel"].apply(lambda s: (s == "Diesel").mean()) * 100).round(1),
        "pct_dealer": (g["seller_type"].apply(lambda s: (s != "Individual").mean()) * 100).round(1),
        "top_brands": g["brand"].apply(lambda s: ", ".join(f"{b} {v:.0%}" for b, v in
                                                           s.value_counts(normalize=True).head(3).items())),
    })
    return prof.reset_index()


def plot_k_selection(k_table, chosen_k):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(k_table.k, k_table.inertia, marker="o", color="#33658a")
    axes[0].set(title="Dirsek yöntemi (inertia)", xlabel="Küme sayısı k", ylabel="Inertia (küme içi kare toplam)")
    axes[1].plot(k_table.k, k_table.silhouette, marker="o", color="#e07a2d")
    axes[1].set(title="Silhouette skoru", xlabel="Küme sayısı k", ylabel="Ortalama silhouette")
    for ax in axes:
        ax.axvline(chosen_k, color="gray", ls="--", label=f"seçilen k = {chosen_k}")
        ax.legend()
    C.save_fig(fig, "clu_elbow_silhouette")


def plot_pca(X, labels, names):
    """PCA yalnız 2B görselleştirme içindir; KMeans tüm ölçeklenmiş özelliklerde çalıştı."""
    pca = PCA(n_components=2, random_state=C.SEED)
    Z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#33658a", "#f6ae2d", "#d1495b", "#55a630", "#7b2cbf", "#2f4858", "#e07a2d", "#86bbd8"]
    for c in sorted(np.unique(labels)):
        m = labels.to_numpy() == c
        ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.5, color=colors[c], label=f"{c}: {names.get(c, c)}")
    ev = pca.explained_variance_ratio_ * 100
    ax.set(title="KMeans kümeleri — PCA 2B izdüşüm", xlabel=f"PC1 (%{ev[0]:.1f} varyans)",
           ylabel=f"PC2 (%{ev[1]:.1f} varyans)")
    ax.legend(markerscale=3)
    C.save_fig(fig, "clu_pca_2d")


def plot_profiles(prof, names):
    cols = ["median_price", "median_age", "median_km", "median_engine_cc", "median_power_bhp", "pct_automatic"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    labels = [f"{c}\n{names.get(c, c)}" for c in prof.cluster]
    for ax, col in zip(axes.ravel(), cols):
        ax.bar(labels, prof[col], color="#2f4858")
        ax.set(title=col, ylabel=col)
        ax.tick_params(axis="x", labelsize=8)
    C.save_fig(fig, "clu_profiles")
