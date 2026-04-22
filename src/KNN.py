"""
手写 KNN 分类（可复用于不同数据集）：
1) 数据清洗复用 data_preprocess.clean_dataframe
2) 距离计算提供循环版与向量化版并计时对比
3) 遍历给定 k 范围，输出最优 k 与准确率
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
try:
    from src.data_preprocess import clean_dataframe
except ImportError:
    from data_preprocess import clean_dataframe

TARGET_COL = "2urvived"
FEATURE_COLS = ["Age", "Fare", "Sex", "sibsp", "Parch", "Pclass", "Embarked"]


def drop_zero_columns(df: pd.DataFrame) -> pd.DataFrame:
    zero_cols = [c for c in df.columns if c == "zero" or c.startswith("zero.")]
    return df.drop(columns=zero_cols, errors="ignore")


def squared_dist_loop(X_test: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """样本对双重 for 循环计算平方距离，仅用于与矩阵版对比耗时。"""
    n_te, d = X_test.shape
    n_tr = X_train.shape[0]
    dist2 = np.empty((n_te, n_tr), dtype=np.float64)
    for i in range(n_te):
        for j in range(n_tr):
            s = 0.0
            for t in range(d):
                v = X_test[i, t] - X_train[j, t]
                s += v * v
            dist2[i, j] = s
    return dist2


def squared_dist_matrix(X_test: np.ndarray, X_train: np.ndarray) -> np.ndarray:
    """
    平方欧氏距离矩阵，向量化：||a_i - b_j||^2 = ||a_i||^2 + ||b_j||^2 - 2 a_i·b_j
    形状 (n_test, n_train)，无 Python 层对样本对的 for 循环。
    """
    a2 = np.sum(X_test * X_test, axis=1, keepdims=True)
    b2 = np.sum(X_train * X_train, axis=1, keepdims=True).T
    cross = X_test @ X_train.T
    return a2 + b2 - 2.0 * cross


def knn_predict_from_dist2(
    dist2: np.ndarray,
    y_train: np.ndarray,
    k: int,
) -> np.ndarray:
    """对每个测试样本取距离最小的 k 个训练标签，多数表决；支持多分类。"""
    n_te, n_tr = dist2.shape
    k = min(k, n_tr)
    classes, y_enc = np.unique(y_train, return_inverse=True)

    part = np.argpartition(dist2, k - 1, axis=1)[:, :k]
    rows = np.arange(n_te)[:, None]
    d_sub = dist2[rows, part]
    order = np.argsort(d_sub, axis=1)
    idx = part[rows, order]
    neigh = y_enc[idx]

    pred_enc = np.empty(n_te, dtype=np.int64)
    for i in range(n_te):
        vals, cnts = np.unique(neigh[i], return_counts=True)
        winners = vals[cnts == cnts.max()]
        if winners.size == 1:
            pred_enc[i] = winners[0]
        else:
            for v in neigh[i]:
                if v in winners:
                    pred_enc[i] = v
                    break
    return classes[pred_enc]


def run_knn_pipeline(
    train_path: str = "titanic_train_knn.csv",
    test_path: str = "titanic_test_knn.csv",
    target_col: str = TARGET_COL,
    feature_cols: list[str] | None = None,
    k_min: int = 3,
    k_max: int = 10,
) -> tuple[int, float]:
    """KNN 主流程：读数据、清洗、预测并返回最优 k 与准确率。"""
    train_raw = drop_zero_columns(pd.read_csv(train_path))
    test_raw = drop_zero_columns(pd.read_csv(test_path))

    if feature_cols is None:
        feature_cols = [c for c in train_raw.columns if c != target_col]
    X_train_df, y_train_s = clean_dataframe(
        train_raw,
        label_col=target_col,
        feature_cols=feature_cols,
    )
    X_test_df, y_true_s = clean_dataframe(
        test_raw,
        label_col=target_col,
        feature_cols=feature_cols,
    )
    # 测试集按训练集 one-hot 后的列对齐，保证特征维度一致。
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0.0)

    X_tr = X_train_df.to_numpy(dtype=np.float64)
    X_te = X_test_df.to_numpy(dtype=np.float64)
    y_train = y_train_s.to_numpy()
    y_true = y_true_s.to_numpy()

    # --- 距离计算：循环 vs 矩阵，计时对比 ---
    t0 = time.perf_counter()
    d_loop = squared_dist_loop(X_te, X_tr)
    t_loop = time.perf_counter() - t0

    t0 = time.perf_counter()
    d_mat = squared_dist_matrix(X_te, X_tr)
    t_mat = time.perf_counter() - t0

    max_abs_err = float(np.max(np.abs(d_loop - d_mat)))
    print(
        f"距离矩阵最大误差: {max_abs_err:.2e} | "
        f"双重循环耗时: {t_loop*1000:.3f} ms | "
        f"向量化耗时: {t_mat*1000:.3f} ms | "
        f"加速比: {t_loop / t_mat if t_mat > 0 else float('inf'):.2f}x"
    )

    dist2 = d_mat

    print("\nk\t测试准确率")
    best_k, best_acc = None, -1.0
    for k in range(k_min, k_max + 1):
        y_pred = knn_predict_from_dist2(dist2, y_train, k)
        acc = float((y_pred == y_true).mean())
        print(f"{k}\t{acc:.4f}")
        if acc > best_acc:
            best_acc, best_k = acc, k

    print(f"\n测试准确率最高的 k = {best_k}，准确率 = {best_acc:.4f}")
    return best_k, best_acc


def main() -> None:
    run_knn_pipeline()


if __name__ == "__main__":
    main()
