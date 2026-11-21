"""Proje genelinde paylaşılan sabitler: seed, yollar, özellik listeleri."""
from pathlib import Path

SEED = 42  # tüm split / CV / model / KMeans bu seed'den türetilir

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "car_details_v3.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

# Verideki en yeni model yılı 2020 -> araç yaşı referansı sabit (veriden fit edilmez).
REFERENCE_YEAR = 2020
MAX_PLAUSIBLE_KM = 1_000_000

# Modele girebilecek araç özellikleri (hedef ve internal metadata HARİÇ).
NUM_FEATURES = ["vehicle_age", "mileage", "engine", "max_power", "seats"]
LOG_FEATURES = ["km_driven"]  # sağa çarpık -> log1p
CAT_FEATURES = ["brand", "model", "fuel", "seller_type", "transmission", "owner"]
VEHICLE_FEATURES = NUM_FEATURES + LOG_FEATURES + CAT_FEATURES

TARGET_REG = "selling_price"

# Sınıflandırma: ilanı galerici mi (Dealer + Trustmark Dealer) yoksa bireysel satıcı mı verdi?
# Kaynak kolon seller_type X'ten çıkarılır; ilan fiyatı X'te kalır (hoca onayı).
CLF_SOURCE = "seller_type"
TARGET_CLF = "is_dealer"
CLASS_NAMES = ["Individual", "Dealer"]
CLF_LOG_FEATURES = LOG_FEATURES + [TARGET_REG]
CLF_CAT_FEATURES = [c for c in CAT_FEATURES if c != CLF_SOURCE]
CLF_FEATURES = NUM_FEATURES + CLF_LOG_FEATURES + CLF_CAT_FEATURES

# Kümeleme: fiyat dahil sayısal karakteristikler -> fiyat segmentleri.
CLUSTER_FEATURES = ["selling_price", "vehicle_age", "km_driven", "engine", "max_power", "mileage", "seats"]
CLUSTER_LOG_FEATURES = ["selling_price", "km_driven"]  # sağa çarpık -> log1p


def ensure_output_dirs():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name):
    """Figürü outputs/figures altına kaydeder ve (notebook'ta) gösterir."""
    import matplotlib.pyplot as plt

    ensure_output_dirs()
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130)
    plt.show()
    plt.close(fig)


def save_table(df, name, index=False):
    ensure_output_dirs()
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    return df
