"""Sınıflandırma: (araç özellikleri + ilan fiyatı) -> ilanı galerici mi (Dealer) yoksa bireysel satıcı mı verdi?

Senaryo: platform, "bireysel" beyan edilip galeri ilanına benzeyen ilanları inceleme kuyruğuna almak ister.
Model beyan edilmiş etiketle eğitilir; "Individual" olup yüksek Dealer olasılığı alan ilanlar şüpheli adaydır.
Sınıflar dengesiz (~%10 Dealer): model seçimi PR-AUC (average precision) ile, karar eşiği Dealer-F1 için
yalnız train CV'de ayarlanır.
"""
import inspect

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
                             average_precision_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, TunedThresholdClassifierCV,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from . import config as C
from .data import build_preprocessor


def build_pipeline(estimator, features=C.CLF_FEATURES):
    prep = build_preprocessor(num=[c for c in C.NUM_FEATURES if c in features],
                              log=[c for c in C.CLF_LOG_FEATURES if c in features],
                              cat=[c for c in C.CLF_CAT_FEATURES if c in features])
    return Pipeline([("prep", prep), ("model", estimator)])


def candidates():
    return [
        ("Baseline (Dummy most_frequent)", DummyClassifier(strategy="most_frequent"), {}),
        # class_weight='balanced': azınlık sınıfı (Dealer) hatası ~9 kat ağır cezalandırılır.
        ("RandomForest", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=C.SEED),
         {"model__max_depth": [None, 20], "model__min_samples_leaf": [1, 5]}),
        # MLPClassifier class_weight desteklemez; dengesizlik ayarlanan karar eşiğiyle telafi edilir.
        ("MLP (ANN)", MLPClassifier(max_iter=500, early_stopping=True, random_state=C.SEED),
         {"model__hidden_layer_sizes": [(64,), (128, 64)], "model__alpha": [1e-4, 1e-2]}),
    ]


def scores(model, X, y):
    proba, pred = model.predict_proba(X)[:, 1], model.predict(X)
    return {"pr_auc": average_precision_score(y, proba),
            "f1": f1_score(y, pred, zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "macro_f1": f1_score(y, pred, average="macro")}


def _fit_comment(train_ap, test_ap, prevalence):
    if test_ap < prevalence + 0.02:
        return "Şans seviyesi (PR-AUC ≈ Dealer oranı): alt sınır."
    gap = train_ap - test_ap
    if gap < 0.05:
        return f"Train-test PR-AUC farkı {gap:.3f}: dengeli uyum."
    if gap < 0.15:
        return f"Train-test PR-AUC farkı {gap:.3f}: hafif aşırı uyum."
    return f"Train-test PR-AUC farkı {gap:.3f}: belirgin aşırı uyum (ezber)."


def run_classification(df):
    """Stratified 80/20 -> yalnız train'de GridSearchCV (PR-AUC) -> yalnız train'de eşik ayarı -> train/test skorları."""
    train, test = train_test_split(df, test_size=0.2, stratify=df[C.TARGET_CLF], random_state=C.SEED)
    X_tr, y_tr = train[C.CLF_FEATURES], train[C.TARGET_CLF]
    X_te, y_te = test[C.CLF_FEATURES], test[C.TARGET_CLF]
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)

    models, pipelines, cv_tables, rows = {}, {}, {}, []
    for name, est, grid in candidates():
        gs = GridSearchCV(build_pipeline(est), grid, cv=cv, scoring="average_precision",
                          return_train_score=True, n_jobs=-1).fit(X_tr, y_tr)
        res = pd.DataFrame(gs.cv_results_)
        cv_tables[name] = pd.DataFrame({
            "params": res["params"].astype(str), "cv_pr_auc": res["mean_test_score"],
            "cv_std": res["std_test_score"], "cv_train_pr_auc": res["mean_train_score"],
        }).sort_values("cv_pr_auc", ascending=False)
        pipelines[name] = gs.best_estimator_
        row = {"model": name, "best_params": str(gs.best_params_), "cv_pr_auc": gs.best_score_,
               "cv_std": res.loc[gs.best_index_, "std_test_score"], "threshold": 0.5, "cv_f1": np.nan}
        if name.startswith("Baseline"):
            models[name] = gs.best_estimator_
        else:
            # Hiperparametreler sabit; Dealer-F1'i en yüksek yapan eşik yine yalnız train CV fold'larında seçilir.
            tuned = TunedThresholdClassifierCV(gs.best_estimator_, scoring="f1", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
            models[name] = tuned
            row.update(threshold=tuned.best_threshold_, cv_f1=tuned.best_score_)
        rows.append(row)

    # --- Seçim ve eşik CV ile tamamlandı; test kümesi burada ilk kez kullanılıyor. ---
    prevalence = y_tr.mean()
    for row in rows:
        m = models[row["model"]]
        row.update({f"train_{k}": v for k, v in scores(m, X_tr, y_tr).items()})
        row.update({f"test_{k}": v for k, v in scores(m, X_te, y_te).items()})
        row["comment"] = _fit_comment(row["train_pr_auc"], row["test_pr_auc"], prevalence)
    results = pd.DataFrame(rows)
    best = results.iloc[1:]["cv_pr_auc"].idxmax()
    return {"train": train, "test": test, "models": models, "pipelines": pipelines, "cv": cv,
            "cv_tables": cv_tables, "results": results, "best_model": results.loc[best, "model"]}


def format_results(results):
    r = results
    tt = lambda a, b: [f"{x:.3f} / {y:.3f}" for x, y in zip(a, b)]
    return pd.DataFrame({
        "Model": r["model"],
        "CV PR-AUC": [f"{m:.3f} ± {s:.3f}" for m, s in zip(r.cv_pr_auc, r.cv_std)],
        "PR-AUC (train / test)": tt(r.train_pr_auc, r.test_pr_auc),
        "Dealer-F1 (train / test)": tt(r.train_f1, r.test_f1),
        "Eşik": r.threshold.round(3),
        "Accuracy": r.test_accuracy.round(3), "Precision": r.test_precision.round(3),
        "Recall": r.test_recall.round(3), "Macro-F1": r.test_macro_f1.round(3),
        "Yorum": r["comment"],
    })


def test_predictions(out, model_name=None):
    model = out["models"][model_name or out["best_model"]]
    te = out["test"]
    X = te[C.CLF_FEATURES]
    return te.assign(pred=model.predict(X), proba_dealer=model.predict_proba(X)[:, 1])


def per_class_report(out, model_name=None):
    te = test_predictions(out, model_name)
    rep = classification_report(te[C.TARGET_CLF], te["pred"], target_names=C.CLASS_NAMES, output_dict=True)
    return pd.DataFrame(rep).T.round(3)


def suspicious_individuals(out, n=10, model_name=None):
    """Senaryonun çıktısı: 'Individual' beyan edilmiş ama modelin en çok galeriye benzettiği test ilanları."""
    te = test_predictions(out, model_name)
    cols = ["brand", "model", "vehicle_age", "km_driven", "owner", C.TARGET_REG, "proba_dealer"]
    return te[te[C.TARGET_CLF] == 0].nlargest(n, "proba_dealer")[cols].round({"proba_dealer": 3})


# ------------------------------------------------------------------------- plots
def plot_class_distribution(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    vc = df[C.CLF_SOURCE].value_counts()
    axes[0].bar(vc.index, vc.values, color=["#33658a", "#e07a2d", "#d1495b"])
    axes[0].set(title="Ham seller_type dağılımı", xlabel="seller_type", ylabel="İlan sayısı")
    parts = {"tümü": df, "train": out["train"], "test": out["test"]}
    pct = [part[C.TARGET_CLF].mean() * 100 for part in parts.values()]
    axes[1].bar(list(parts), pct, color="#e07a2d")
    for i, p in enumerate(pct):
        axes[1].text(i, p, f"%{p:.1f}", ha="center", va="bottom")
    axes[1].set(title="Dealer oranı (stratified split korur)", xlabel="Küme", ylabel="Dealer %")
    C.save_fig(fig, "clf_class_distribution")


def plot_confusion_matrices(out):
    names = [n for n in out["models"] if not n.startswith("Baseline")]
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 5))
    for ax, name in zip(np.atleast_1d(axes), names):
        te = test_predictions(out, name)
        ConfusionMatrixDisplay.from_predictions(te[C.TARGET_CLF], te["pred"], display_labels=C.CLASS_NAMES,
                                                ax=ax, cmap="Blues", colorbar=False)
        ax.set(title=f"{name} — test (eşik {out['results'].set_index('model').loc[name, 'threshold']:.2f})",
               xlabel="Tahmin edilen sınıf", ylabel="Gerçek sınıf")
    C.save_fig(fig, "clf_confusion_matrices")


def plot_pr_curves(out):
    fig, ax = plt.subplots(figsize=(7, 5))
    te = out["test"]
    use_curve_kw = "curve_kwargs" in inspect.signature(PrecisionRecallDisplay.from_estimator).parameters
    for name, color in zip(out["models"], ["gray", "#33658a", "#e07a2d"]):
        style = {"curve_kwargs": {"color": color}} if use_curve_kw else {"color": color}
        PrecisionRecallDisplay.from_estimator(out["models"][name], te[C.CLF_FEATURES], te[C.TARGET_CLF],
                                              ax=ax, name=name, **style)
    ax.set(title="Precision-Recall eğrisi (test, pozitif sınıf = Dealer)", xlabel="Recall", ylabel="Precision")
    C.save_fig(fig, "clf_pr_curves")
