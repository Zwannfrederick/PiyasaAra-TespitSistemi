"""Sınıflandırma için leakage / sanity kontrolleri ve fiyat ablation deneyi."""
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from . import config as C
from .classification import build_pipeline


def used_input_columns(model):
    """Fit edilmiş modelin ColumnTransformer'ının gerçekten tükettiği kolonlar (eşik sarmalayıcısı açılarak)."""
    pipe = getattr(model, "estimator_", model)
    ct = pipe.named_steps["prep"]
    return [c for name, _, cols in ct.transformers_ if name != "remainder" for c in cols]


def feature_audit(out):
    """Hedef (is_dealer) ve kaynağı (seller_type) modele girdi mi? Fiyat bilinçli olarak girer (hoca onayı)."""
    rows = []
    for name, model in out["models"].items():
        used = used_input_columns(model)
        rows.append({"model": name, "n_input_columns": len(used),
                     f"uses_{C.TARGET_CLF}": C.TARGET_CLF in used,
                     f"uses_{C.CLF_SOURCE}": C.CLF_SOURCE in used,
                     f"uses_{C.TARGET_REG} (izinli)": C.TARGET_REG in used})
    return pd.DataFrame(rows)


def split_overlap(out):
    """Test satırlarının özellik vektörü birebir train'de var mı? Varsa model ezberle 'kazanabilir'."""
    key = lambda df: pd.util.hash_pandas_object(df[C.CLF_FEATURES], index=False)  # NaN güvenli satır parmak izi
    tr, te = out["train"], out["test"]
    seen = key(te).isin(set(key(tr)))
    return pd.DataFrame([{"test_rows": len(te), "feature_vector_seen_in_train": int(seen.sum()),
                          "pct": round(seen.mean() * 100, 2)}])


def price_ablation(out):
    """FULL vs FİYATSIZ vs YALNIZ FİYAT. CV ile seçilmiş hiperparametreler, yalnız train CV (PR-AUC); test'e dokunulmaz."""
    variants = {"full": C.CLF_FEATURES,
                "no_price": [c for c in C.CLF_FEATURES if c != C.TARGET_REG],
                "price_only": [C.TARGET_REG]}
    tr = out["train"]
    rows = []
    for name, pipe in out["pipelines"].items():
        if name.startswith("Baseline"):
            continue
        for variant, cols in variants.items():
            s = cross_val_score(build_pipeline(clone(pipe.named_steps["model"]), cols), tr[cols], tr[C.TARGET_CLF],
                                cv=out["cv"], scoring="average_precision", n_jobs=-1)
            rows.append({"model": name, "variant": variant, "cv_pr_auc": s.mean(), "cv_std": s.std()})
    return pd.DataFrame(rows).round(3)
