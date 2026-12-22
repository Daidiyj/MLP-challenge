import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from challenger import time_weights, train, predict, read_split


class TestMLP(unittest.TestCase):
    def test_calendar(self):
        dates = pd.Series(["2026-06-30", "2026-03-31", "2026-04-01", "2025-07-01"])
        w, mid = time_weights(dates, "2025-07-01", "2026-06-30")
        self.assertEqual(str(mid.date()), "2026-04-01")
        np.testing.assert_array_equal(w, [1, .25, 1, .25])
        with self.assertRaises(ValueError):
            time_weights(dates, "2025-07-02", "2026-06-30")

    def test_roundtrip(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            root = Path(d)
            out = root / "artifacts"
            sets = root / "train_valid_test_sets"
            for folder in (sets, root / "RFE", root / "predict_sets"):
                folder.mkdir()
            pd.to_pickle(["amount", "count"], root / "RFE/rfe_selection_rfe_features.pkl")
            rng = np.random.default_rng(42)
            for name, date, n in [("train","2025-07-01",365), ("valid","2026-07-01",60),
                                  ("test","2026-09-01",60)]:
                x = pd.DataFrame(dict(alert_id=[name+str(i) for i in range(n)],
                                      alert_dt=pd.date_range(date, periods=n),
                                      amount=rng.normal(size=n), count=rng.random(n)))
                x["STR"] = x.amount > .7
                x.loc[0,"amount"] = np.inf
                x.loc[1,"count"] = np.nan
                x.to_pickle(sets / f"X_{name}.pkl")
                x[["STR"]].to_pickle(sets / f"y_{name}.pkl")
            x[["count","alert_id","amount"]].to_pickle(root / "predict_sets/X_predict.pkl")
            p = train(root, out, "2025-07-01", "2026-06-30", epochs=3)
            report = json.loads((out / "metrics.json").read_text())
            self.assertEqual(report["early_count"], 274)
            self.assertEqual(report["late_count"], 91)
            self.assertEqual(report["late_from"], "2026-04-01")
            result = predict(root, out)
            np.testing.assert_allclose(result.predicted_risk_score, p * 100, atol=1e-5)
            self.assertTrue(result.predicted_risk_score.between(0, 100).all())
            x[["STR"]].iloc[::-1].to_pickle(sets / "y_test.pkl")
            with self.assertRaises(ValueError):
                read_split(root, "test")


if __name__ == "__main__":
    unittest.main()
