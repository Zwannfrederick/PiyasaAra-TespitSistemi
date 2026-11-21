"""Veri yükleme, temizleme, EDA özetleri ve ortak preprocessing (ColumnTransformer)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C


def load_raw(path=C.RAW_CSV):
    return pd.read_csv(path)


def _leading_number(series):
    """'23.4 kmpl' -> 23.4, '1248 CC' -> 1248; '0', ' bhp', NaN -> NaN."""
    num = pd.to_numeric(series.astype(str).str.extract(r"^\s*([\d.]+)")[0], errors="coerce")
    return num.where(num > 0)


def clean(raw):
    """Ham veriyi temizler; (df, cleaning_log) döndürür. Her karar log'a gerekçesiyle yazılır."""
    log = []

    def step(name, before, after, reason):
        log.append({"step": name, "rows_before": before, "rows_after": after,
                    "removed": before - after, "reason": reason})

    df = raw.copy()
    n = len(df)
    df = df.drop_duplicates()
    step("drop_exact_duplicates", n, len(df),
         "Tüm kolonları aynı olan kayıtlar aynı ilanın tekrarıdır; train/test arasında sızıntı yaratır.")

    n = len(df)
    df = df[df["km_driven"] <= C.MAX_PLAUSIBLE_KM]
    step("drop_implausible_km", n, len(df),
         f"km_driven > {C.MAX_PLAUSIBLE_KM:,} (1.5M ve 2.36M km) fiziksel olarak tutarsız.")

    df = df.assign(
        brand=df["name"].str.split().str[0],
        model=df["name"].str.split().str[:2].str.join(" "),
        vehicle_age=C.REFERENCE_YEAR - df["year"],
        mileage=_leading_number(df["mileage"]),
        engine=_leading_number(df["engine"]),
        max_power=_leading_number(df["max_power"]),
    )
    step("parse_units", len(df), len(df),
         "mileage/engine/max_power birimlerinden ayrıştırıldı; max_power '0' veya boş -> NaN (imputer ile doldurulur).")
    step("drop_columns", len(df), len(df),
         "torque (Nm/kgm/rpm karışık format), name (2058 benzersiz varyant -> brand/model türetildi), "
         "year (vehicle_age ile temsil edildi) modelden çıkarıldı.")

    df = df.drop(columns=["torque", "name", "year"])
    n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    step("drop_feature_space_duplicates", n, len(df),
         "Yalnız varyant adı/torque yazımı farklı, model girdisi + fiyatı birebir aynı kayıtlar; "
         "train/test'e bölünürse aynı satır iki tarafta olur.")
    # Sınıflandırma hedefi: Trustmark Dealer (~30 ilan) tek başına sınıf olamayacak kadar az -> Dealer ile birleşir.
    df[C.TARGET_CLF] = (df[C.CLF_SOURCE] != "Individual").astype(int)
    step("derive_is_dealer", len(df), len(df),
         "is_dealer = seller_type != 'Individual' (Dealer + Trustmark Dealer = 1). seller_type sınıflandırmada X'e girmez.")
    return df, pd.DataFrame(log)


# --------------------------------------------------------------------------- EDA
def eda_overview(raw):
    """Kolon tipi, eksik değer, benzersiz değer sayısı tablosu (ham veri üzerinde)."""
    return pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "n_missing": raw.isna().sum(),
        "pct_missing": (raw.isna().mean() * 100).round(2),
        "n_unique": raw.nunique(),
        "example": raw.iloc[0],
    })


def eda_categorical(df, cols=("fuel", "seller_type", "transmission", "owner", "brand")):
    out = []
    for c in cols:
        vc = df[c].value_counts()
        out.append(pd.DataFrame({"column": c, "category": vc.index, "count": vc.values,
                                 "pct": (vc.values / len(df) * 100).round(2)}))
    return pd.concat(out, ignore_index=True)


def plot_price_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df[C.TARGET_REG] / 1e5, bins=60, color="#33658a")
    axes[0].set(title="Satış fiyatı dağılımı (ham)", xlabel="Fiyat (lakh INR = 100.000 INR)", ylabel="Araç sayısı")
    axes[1].hist(np.log10(df[C.TARGET_REG]), bins=60, color="#86bbd8")
    axes[1].set(title="Satış fiyatı dağılımı (log10)", xlabel="log10(fiyat INR)", ylabel="Araç sayısı")
    C.save_fig(fig, "eda_price_distribution")


def plot_numeric_distributions(df):
    cols = ["vehicle_age", "km_driven", "mileage", "engine", "max_power", "seats"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, c in zip(axes.ravel(), cols):
        ax.hist(df[c].dropna(), bins=40, color="#2f4858")
        ax.set(title=c, xlabel=c, ylabel="Araç sayısı")
    C.save_fig(fig, "eda_numeric_distributions")


# ------------------------------------------------------------------ preprocessing
def build_preprocessor(num=C.NUM_FEATURES, log=C.LOG_FEATURES, cat=C.CAT_FEATURES):
    """Ortak ColumnTransformer. Sadece listelenen kolonlar kullanılır (remainder='drop'),
    bu yüzden hedef kolonlar (selling_price / is_dealer / seller_type) listede yoksa modele giremez.
    Pipeline içinde olduğu için imputer/scaler/encoder yalnız o fold'un eğitim verisinde fit edilir."""
    parts = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), list(num)),
        ("log", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("log1p", FunctionTransformer(np.log1p)),
                          ("scale", StandardScaler())]), list(log)),
        # min_frequency=5: eğitimde 5'ten az görülen marka/model 'infrequent' grubuna toplanır;
        # test'te görülmeyen kategori de aynı gruba düşer (handle_unknown).
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5))]),
         list(cat)),
    ]
    return ColumnTransformer([p for p in parts if p[2]], remainder="drop")
