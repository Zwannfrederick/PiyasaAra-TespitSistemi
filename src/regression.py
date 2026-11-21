"""Regresyon: araç özellikleri -> beklenen piyasa fiyatı (selling_price)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import config as C
from .data import build_preprocessor


def _log_target(estimator):
    # Fiyat çok sağa çarpık (30k–10M INR): model standartlaştırılmış log1p(fiyat) öğrenir, tahmin geri
    # çevrilir. Standartlaştırma ANN için kritik: ölçeksiz log hedefte nadir lüks araçlarda çıktı sapması
    # expm1 ile milyarlarca INR'ye patlıyordu. Metrikler yine orijinal INR ölçeğinde hesaplanır.
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", build_preprocessor()), ("model", estimator)]),
        transformer=make_pipeline(FunctionTransformer(np.log1p, inverse_func=np.expm1), StandardScaler()))


def candidates():
    """(isim, estimator, param_grid). Grid yalnız eğitim kümesinde CV ile aranır."""
    return [
        ("Baseline (Dummy mean)",
         Pipeline([("prep", build_preprocessor()), ("model", DummyRegressor(strategy="mean"))]), {}),
        ("RandomForest",
         _log_target(RandomForestRegressor(n_estimators=300, random_state=C.SEED)),
         {"regressor__model__min_samples_leaf": [1, 3],
          "regressor__model__max_features": [0.5, 1.0]}),
        ("MLP (ANN)",
         _log_target(MLPRegressor(max_iter=1000, early_stopping=True, random_state=C.SEED)),
         {"regressor__model__hidden_layer_sizes": [(64,), (128, 64)],
          "regressor__model__alpha": [1e-4, 1e-2]}),
    ]


def reg_metrics(y, pred):
    mse = mean_squared_error(y, pred)
    return {"MAE": mean_absolute_error(y, pred), "MSE": mse, "RMSE": np.sqrt(mse),
            "R2": r2_score(y, pred), "MAPE": mean_absolute_percentage_error(y, pred)}


def _fit_comment(train_r2, test_r2):
    if test_r2 < 0.05:
        return "Ortalama tahmini: öğrenme yok (alt sınır)."
    gap = train_r2 - test_r2
    if gap < 0.05:
        return f"Train-test R² farkı {gap:.3f}: dengeli uyum."
    if gap < 0.15:
        return f"Train-test R² farkı {gap:.3f}: hafif aşırı uyum."
    return f"Train-test R² farkı {gap:.3f}: belirgin aşırı uyum."


def run_regression(df):
    """80/20 split -> her aday için 5-fold CV (yalnız train) -> train/test metrikleri.
    Test kümesi yalnız en sonda, seçim tamamlandıktan sonra kullanılır."""
    train, test = train_test_split(df, test_size=0.2, random_state=C.SEED)
    X_tr, y_tr = train[C.VEHICLE_FEATURES], train[C.TARGET_REG]
    X_te, y_te = test[C.VEHICLE_FEATURES], test[C.TARGET_REG]
    cv = KFold(n_splits=5, shuffle=True, random_state=C.SEED)

    fitted, cv_tables, rows = {}, {}, []
    for name, est, grid in candidates():
        gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error",
                          return_train_score=True, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        fitted[name] = gs.best_estimator_
        res = pd.DataFrame(gs.cv_results_)
        cv_tables[name] = pd.DataFrame({
            "params": res["params"].astype(str),
            "cv_rmse_mean": -res["mean_test_score"], "cv_rmse_std": res["std_test_score"],
            "cv_train_rmse": -res["mean_train_score"]}).sort_values("cv_rmse_mean")
        rows.append({"model": name, "best_params": str(gs.best_params_),
                     "cv_rmse": -gs.best_score_,
                     "cv_rmse_std": res.loc[gs.best_index_, "std_test_score"]})

    # --- Model seçimi CV ile bitti; test kümesi burada ilk kez kullanılıyor. ---
    for row in rows:
        model = fitted[row["model"]]
        tr, te = reg_metrics(y_tr, model.predict(X_tr)), reg_metrics(y_te, model.predict(X_te))
        for k in tr:
            row[f"train_{k}"], row[f"test_{k}"] = tr[k], te[k]
        row["comment"] = _fit_comment(tr["R2"], te["R2"])
    results = pd.DataFrame(rows)
    best = results.iloc[1:]["cv_rmse"].idxmin()  # baseline hariç en düşük CV RMSE
    return {"train": train, "test": test, "models": fitted, "results": results,
            "cv_tables": cv_tables, "best_model": results.loc[best, "model"]}


def format_results(results):
    """Ödevdeki tablo biçimi: hücrelerde 'train / test'. Fiyat metrikleri bin INR."""
    f = lambda a, b, s=1e3, d=1: f"{a / s:,.{d}f} / {b / s:,.{d}f}"
    return pd.DataFrame({
        "Model": results["model"],
        "CV RMSE (bin INR)": [f"{m / 1e3:,.1f} ± {s / 1e3:,.1f}" for m, s in zip(results.cv_rmse, results.cv_rmse_std)],
        "MAE (bin INR)": [f(a, b) for a, b in zip(results.train_MAE, results.test_MAE)],
        "MSE (10^9 INR²)": [f(a, b, 1e9, 2) for a, b in zip(results.train_MSE, results.test_MSE)],
        "RMSE (bin INR)": [f(a, b) for a, b in zip(results.train_RMSE, results.test_RMSE)],
        "R²": [f(a, b, 1, 3) for a, b in zip(results.train_R2, results.test_R2)],
        "MAPE (%)": [f(a, b, 0.01, 1) for a, b in zip(results.train_MAPE, results.test_MAPE)],
        "Yorum": results["comment"],
    })


# ------------------------------------------------------------------------- plots
def plot_actual_vs_predicted(out):
    test = out["test"]
    names = [n for n in out["models"] if not n.startswith("Baseline")]
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 5))
    for ax, name in zip(np.atleast_1d(axes), names):
        pred = out["models"][name].predict(test[C.VEHICLE_FEATURES])
        y = test[C.TARGET_REG]
        ax.scatter(y, pred, s=8, alpha=0.4, color="#33658a", label="Test araçları")
        lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
        ax.plot(lims, lims, color="#d1495b", lw=1.5, label="Mükemmel tahmin (y = x)")
        ax.set(xscale="log", yscale="log", title=f"{name}: Gerçek vs Tahmin (test)",
               xlabel="Gerçek fiyat (INR, log)", ylabel="Tahmin fiyat (INR, log)")
        ax.legend()
    C.save_fig(fig, "reg_actual_vs_predicted")


def plot_residuals(out):
    test = out["test"]
    names = [n for n in out["models"] if not n.startswith("Baseline")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, color in zip(names, ["#33658a", "#f6ae2d"]):
        pred = out["models"][name].predict(test[C.VEHICLE_FEATURES])
        rel = (test[C.TARGET_REG] - pred) / test[C.TARGET_REG] * 100
        ax.hist(rel.clip(-150, 150), bins=60, alpha=0.6, color=color, label=name)
    ax.axvline(0, color="black", lw=1)
    ax.set(title="Göreli hata dağılımı (test): (gerçek − tahmin) / gerçek",
           xlabel="Göreli hata (%) [±150'de kırpıldı]", ylabel="Araç sayısı")
    ax.legend()
    C.save_fig(fig, "reg_residual_distribution")


def plot_model_comparison(results):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(results))
    w = 0.27
    ax.bar(x - w, results.cv_rmse / 1e3, w, label="CV RMSE (train, 5-fold)", color="#86bbd8")
    ax.bar(x, results.train_RMSE / 1e3, w, label="Train RMSE", color="#33658a")
    ax.bar(x + w, results.test_RMSE / 1e3, w, label="Test RMSE", color="#f6ae2d")
    ax.set_xticks(x, results.model)
    ax.set(title="Regresyon model karşılaştırması (düşük daha iyi)", ylabel="RMSE (bin INR)")
    ax.legend()
    C.save_fig(fig, "reg_model_comparison")
