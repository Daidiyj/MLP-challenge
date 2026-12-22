"""Standalone APM challenger. Only load trusted model and Kedro pickle files."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.metrics import auc, precision_recall_curve, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
INPUT = Path("data/05_model_input/model_training_and_inferencing")


def time_weights(dates, start, end):
    """Apply the higher weight starting on April 1, 2026."""
    days = pd.to_datetime(dates, errors="raise").dt.normalize()
    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if not first < last or not days.between(first, last).all():
        raise ValueError("训练日期缺失或超出指定区间，请核对 --start 和 --end")
    cutoff = pd.Timestamp("2026-04-01")
    return np.where(days < cutoff, 0.25, 1.0), cutoff


def network(size):
    return nn.Sequential(
        nn.Linear(size, 256), nn.ReLU(), nn.Dropout(.3),
        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(.2),
        nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.1),
        nn.Linear(64, 1)
    )


def matrix(frame, features):
    if not features or len(set(features)) != len(features):
        raise ValueError("特征列表为空或有重复")
    forbidden = {"str", "alert_dt", "alert_id", "case_id", "sample_weight", "str_help"}
    if forbidden.intersection(str(f).lower() for f in features):
        raise ValueError("特征列表包含标签、日期、标识符或样本权重")
    ids = frame["alert_id"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("alert_id 必须非空且唯一")
    return frame.loc[:, features].astype(float).replace([np.inf, -np.inf], np.nan)


def read_split(root, name):
    folder = root / "train_valid_test_sets"
    x = pd.read_pickle(folder / f"X_{name}.pkl")
    y = pd.read_pickle(folder / f"y_{name}.pkl")
    if isinstance(y, pd.DataFrame):
        y = y["STR"]
    if not x.index.equals(y.index) or not x.index.is_unique:
        raise ValueError(f"{name} 的 X 和 y 索引不一致或重复")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"{name} 需要同时包含正负样本且标签无缺失")
    if "STR" in x and not np.array_equal(x["STR"], y):
        raise ValueError(f"{name} 标签与 X 中的 STR 不匹配")
    return x, torch.tensor(y.to_numpy(dtype=np.float32))


@torch.no_grad()
def score(model, x):
    model.eval()
    return torch.cat([model(batch).flatten().sigmoid() for batch in x.split(4096)]).numpy()


def metrics(y, p):
    y = y.numpy()
    precision, recall, _ = precision_recall_curve(y, p)
    k = int(np.ceil(.1 * len(y)))
    top = np.argsort(-p, kind="stable")[:k]
    return dict(pr_auc=float(auc(recall, precision)),
                brier=float(brier_score_loss(y, p)),
                top10_str_coverage=float(y[top].sum() / y.sum()))


def train(root, out, start, end, epochs=100, patience=10, seed=42):
    torch.manual_seed(seed)
    features = list(pd.read_pickle(root / "RFE/rfe_selection_rfe_features.pkl"))
    tr, y = read_split(root, "train")
    va, vy = read_split(root, "valid")
    te, ty = read_split(root, "test")
    raw, cutoff = time_weights(tr.alert_dt, start, end)
    vd, td = (pd.to_datetime(f.alert_dt).dt.normalize() for f in (va, te))
    if vd.isna().any() or td.isna().any() or not pd.Timestamp(end) < vd.min() <= vd.max() < td.min():
        raise ValueError("训练、验证、测试窗口须按时间先后排列且不重叠")
    if pd.concat([f.alert_id for f in (tr, va, te)]).duplicated().any():
        raise ValueError("训练、验证或测试集间存在重复 alert_id")
    pre = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                        StandardScaler())
    pre.fit(matrix(tr, features))

    def transform(frame):
        return torch.tensor(pre.transform(matrix(frame, features)), dtype=torch.float32)

    weights = torch.tensor(raw / raw.mean(), dtype=torch.float32)
    loader = DataLoader(TensorDataset(transform(tr), y, weights), batch_size=256, shuffle=True)
    valid = transform(va)
    model = network(len(features))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    best, best_epoch, state = -1, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, target, weight in loader:
            optimizer.zero_grad()
            loss = (criterion(model(x).flatten(), target) * weight).mean()
            loss.backward()
            optimizer.step()
        metric = metrics(vy, score(model, valid))["pr_auc"]
        if metric > best:
            best, best_epoch, state = metric, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if state is None:
        raise ValueError("未得到有效模型，请检查训练轮数和输入")
    model.load_state_dict(state)
    test_scores = score(model, transform(te))
    report = dict(start=start, end=end, late_from=str(cutoff.date()), seed=seed,
                  early_count=int((raw == .25).sum()), late_count=int((raw == 1).sum()),
                  best_epoch=best_epoch, validation=metrics(vy, score(model, valid)),
                  test=metrics(ty, test_scores))
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((features, pre), out / "preprocess.pkl")
    torch.save(state, out / "mlp.pt")
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
    return test_scores


def predict(root, out):
    features, pre = pd.read_pickle(out / "preprocess.pkl")
    model = network(len(features))
    model.load_state_dict(torch.load(out / "mlp.pt", map_location="cpu", weights_only=True))
    frame = pd.read_pickle(root / "predict_sets/X_predict.pkl")
    x = torch.tensor(pre.transform(matrix(frame, features)), dtype=torch.float32)
    result = frame[["alert_id"]].copy()
    result["predicted_risk_score"] = score(model, x) * 100
    result.to_csv(out / "mlp_scores.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "predict"])
    parser.add_argument("--project", type=Path, default=BASE.parent / "apm_kedro-master")
    parser.add_argument("--out", type=Path, default=BASE / "artifacts")
    parser.add_argument("--start", default="2025-07-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.command == "train":
        train(args.project / INPUT, args.out, args.start, args.end, args.epochs)
    else:
        predict(args.project / INPUT, args.out)
