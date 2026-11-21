"""Hızlı sanity testleri (stdlib unittest): `python -m unittest discover tests`"""
import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from src import config as C
from src import data
from src.classification import build_pipeline
from src.clustering import scaled_matrix


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.log = data.clean(data.load_raw())

    def test_shape_and_no_duplicates(self):
        self.assertGreaterEqual(len(self.df), 1000)
        self.assertEqual(self.df.duplicated().sum(), 0)

    def test_unit_parsing(self):
        parsed = data._leading_number(pd.Series(["23.4 kmpl", "1248 CC", "0", " bhp", None]))
        self.assertEqual(parsed.iloc[0], 23.4)
        self.assertEqual(parsed.iloc[1], 1248)
        self.assertTrue(parsed.iloc[2:].isna().all())

    def test_dealer_target_is_real_and_binary(self):
        y = self.df[C.TARGET_CLF]
        self.assertEqual(set(y.unique()), {0, 1})
        self.assertTrue((y == (self.df[C.CLF_SOURCE] != "Individual")).all())
        self.assertTrue(0.05 < y.mean() < 0.20)  # ~%10 Dealer: dengesiz

    def test_feature_lists(self):
        self.assertNotIn(C.TARGET_REG, C.VEHICLE_FEATURES)
        for bad in (C.TARGET_CLF, C.CLF_SOURCE):
            self.assertNotIn(bad, C.CLF_FEATURES)
        self.assertIn(C.TARGET_REG, C.CLF_FEATURES)  # ilan fiyatı sınıflandırmada bilinçli olarak girdi
        self.assertIn(C.TARGET_REG, C.CLUSTER_FEATURES)  # kümeleme fiyat segmentleri arar
        self.assertNotIn(C.TARGET_CLF, C.CLUSTER_FEATURES)

    def test_stratified_split_keeps_dealer_ratio(self):
        tr, te = train_test_split(self.df, test_size=0.2, stratify=self.df[C.TARGET_CLF], random_state=C.SEED)
        self.assertAlmostEqual(tr[C.TARGET_CLF].mean(), te[C.TARGET_CLF].mean(), delta=0.01)

    def test_classification_pipeline_uses_only_whitelist(self):
        pipe = build_pipeline(DummyClassifier()).fit(self.df, self.df[C.TARGET_CLF])
        used = [c for n, _, cols in pipe.named_steps["prep"].transformers_ if n != "remainder" for c in cols]
        self.assertEqual(sorted(used), sorted(C.CLF_FEATURES))

    def test_cluster_matrix_scaled_and_finite(self):
        X = scaled_matrix(self.df)
        self.assertEqual(X.shape, (len(self.df), len(C.CLUSTER_FEATURES)))
        self.assertTrue(np.isfinite(X).all())
        np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
