# MLP Challenger Model

这是独立的 PyTorch 二分类实验，读取 APM 已导出的数据，不执行 Kedro，不写回原项目，也不发布正式模型。

## 运行

建议使用 Python 3.11–3.13 独立环境。在终端依次执行

```bash
cd "$HOME/Desktop/MLP Challenger Model"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_challenger
```

测试会在临时目录模拟数据，输出的测试指标仅用于验证代码。准备好真实数据后再执行

```bash
python challenger.py train --start 2025-07-01 --end 2026-06-30
python challenger.py predict
```

默认原项目在同级 apm_kedro-master 文件夹。可在命令末尾追加 --project "/实际项目路径"。多次实验请用 --out "runs/v1" 区分输出目录，预测也要传入相同目录。重复使用同一目录会覆盖同名结果。

## 输入

只加载可信来源的 pickle 文件。默认从原项目 data/05_model_input/model_training_and_inferencing 下读取

- train_valid_test_sets 中的 X_train.pkl、y_train.pkl、X_valid.pkl、y_valid.pkl、X_test.pkl、y_test.pkl。X 须有 alert_id、alert_dt 和数值特征，y 为 STR 列或 Series。每组索引唯一且逐行一致，沿用上游去重后的时间切分。
- RFE/rfe_selection_rfe_features.pkl 保存特征名列表。请使用对应训练窗口选出的特征，避免测试数据参与特征选择。
- 预测只需 predict_sets/X_predict.pkl，需有 alert_id 和同名特征。训练和预测应沿用相同的上游缺失值约定，已填成 0 的值无法还原为缺失值。

## 方案 A

默认训练窗口为 2025-07-01 至 2026-06-30，含首尾两天。2026-03-31 及以前的训练样本权重为 0.25，2026-04-01 起为 1.0。修改 --start 或 --end 不会移动分界日。全训练集权重统一除以均值，保留 1 比 4 的相对贡献。无类别加权。

无穷值按缺失处理，中位数填充和标准化只在训练集拟合。网络为 256、128、64 三层，使用 ReLU、Dropout、AdamW 和逐样本加权 BCE。默认最多 100 轮，验证 PR-AUC 连续 10 轮未改善则停止。验证和测试均不加权。

## 输出

- artifacts/metrics.json 记录日期分界、两段样本数、最佳轮次、验证及测试 PR-AUC（梯形积分）、Brier 和前 10% 预警 STR 覆盖率。
- artifacts/mlp.pt 和 preprocess.pkl 分别保存最佳网络参数、特征列表及预处理器。
- artifacts/mlp_scores.csv 为 alert_id 和 predicted_risk_score 两列，分数为 sigmoid 输出乘 100。仅用于比较，尚未校准或应用风险分级阈值。
