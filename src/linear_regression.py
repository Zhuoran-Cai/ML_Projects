"""
线性回归实验：最小二乘 + 批量 / 随机 / 小批量梯度下降
数据：X (200, 4), y (200,)
"""

import sys
from typing import Any, Dict

if "--no-show" in sys.argv:
    import matplotlib

    matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

# 中文显示（若报错可注释掉下面两行，图中标题已中英兼备）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# -----------------------------------------------------------------------------
# 数据：与作业一致维度；也可用真实房价数据经采样得到 (200, 4)
# -----------------------------------------------------------------------------
from sklearn.datasets import make_regression

RNG = np.random.RandomState(42)
X_raw, y_raw = make_regression(
    n_samples=200, n_features=4, noise=15.0, random_state=42
)
y_raw = y_raw.astype(np.float64)


def normalize_features(X_train):
    """必做：特征标准化 (零均值单位方差)。"""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_train - mean) / std
    return X_norm, mean, std


def apply_normalization(X, mean, std):
    return (X - mean) / std


# 可选：PCA / ICA 降维或特征变换（本例保留维度便于与最小二乘一致，仅演示接口）
def optional_pca(X, n_components=None):
    from sklearn.decomposition import PCA

    n_components = n_components or X.shape[1]
    pca = PCA(n_components=min(n_components, X.shape[1]))
    return pca.fit_transform(X), pca


def optional_ica(X, n_components=None):
    from sklearn.decomposition import FastICA

    n_components = n_components or X.shape[1]
    k = min(n_components, X.shape[1])
    ica = FastICA(n_components=k, random_state=42, max_iter=1000)
    return ica.fit_transform(X), ica


# 主流程：归一化（必做）；下面两行可打开做 PCA/ICA 实验
X, mean, std = normalize_features(X_raw)
# X, _ = optional_pca(X, n_components=4)
# X, _ = optional_ica(X, n_components=4)

# -----------------------------------------------------------------------------
# 工具：增广设计矩阵（截距）
# -----------------------------------------------------------------------------
def add_bias(X):
    m = X.shape[0]
    return np.column_stack([np.ones(m), X])


# -----------------------------------------------------------------------------
# 1) 最小二乘：闭式解 beta
# -----------------------------------------------------------------------------
def least_squares(X, y):
    """
    求解 min ||Xb - y||^2，X 为原始特征 (无偏置列)，内部拼接 1。
    返回 beta，形状 (n_features + 1,)，[b0, b1, ...]
    """
    Xb = add_bias(X)
    beta, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return beta


def predict_linear(X, beta):
    return add_bias(X) @ beta


def mse_loss(y_pred, y_true):
    return 0.5 * np.mean((y_pred - y_true) ** 2)


# -----------------------------------------------------------------------------
# 2) 可视化：真实值 vs 预测值
# -----------------------------------------------------------------------------
def plot_prediction(y_true, y_pred, title="预测 vs 真实"):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6, edgecolors="k", linewidths=0.3)
    lims = [
        min(y_true.min(), y_pred.min()),
        max(y_true.max(), y_pred.max()),
    ]
    plt.plot(lims, lims, "r--", lw=2, label="y = x")
    plt.xlabel("真实房价 y")
    plt.ylabel("预测房价 y_pred")
    plt.title(title)
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()


def plot_combined_loss_curves(bgd_losses, sgd_losses, mbgd_losses):
    """在同一张图上绘制 BGD / SGD / Mini-batch 的损失曲线（横轴为各自 Epoch 索引）。"""
    plt.figure(figsize=(9, 5.5))
    plt.plot(np.arange(len(bgd_losses)), bgd_losses, color="C0", label="BGD")
    plt.plot(np.arange(len(sgd_losses)), sgd_losses, color="C1", label="SGD")
    plt.plot(np.arange(len(mbgd_losses)), mbgd_losses, color="C2", label="Mini-batch")
    plt.title("Loss Curve")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend(loc="upper right")
    plt.tight_layout()


# -----------------------------------------------------------------------------
# 3) 梯度下降：三种形式
# -----------------------------------------------------------------------------
def batch_gradient_descent(X, y, learning_rate=0.05, n_epochs=2000, tol=1e-9):
    """全批量梯度下降 BGD"""
    Xb = add_bias(X)
    m, n = Xb.shape
    beta = np.zeros(n)
    losses = []

    for _ in range(n_epochs):
        pred = Xb @ beta
        err = pred - y
        loss = mse_loss(pred, y)
        losses.append(loss)
        grad = Xb.T @ err / m
        beta -= learning_rate * grad
        if np.linalg.norm(grad) < tol:
            break

    return beta, losses


def stochastic_gradient_descent(X, y, learning_rate=0.01, n_epochs=50, tol=1e-9):
    """随机梯度下降 SGD：每个样本更新一次"""
    Xb = add_bias(X)
    m, n = Xb.shape
    beta = np.zeros(n)
    losses = []

    for epoch in range(n_epochs):
        idx = RNG.permutation(m)
        for i in idx:
            xi = Xb[i : i + 1]
            yi = y[i]
            pred = (xi @ beta).item()
            err = pred - yi
            grad = (xi.ravel() * err).reshape(-1)
            beta -= learning_rate * grad
        pred_full = Xb @ beta
        loss = mse_loss(pred_full, y)
        losses.append(loss)
        if epoch > 0 and abs(losses[-2] - losses[-1]) < tol:
            break

    return beta, losses


def mini_batch_gradient_descent(
    X, y, learning_rate=0.02, batch_size=16, n_epochs=300, tol=1e-9
):
    """小批量梯度下降"""
    Xb = add_bias(X)
    m, n = Xb.shape
    beta = np.zeros(n)
    losses = []

    for epoch in range(n_epochs):
        idx = RNG.permutation(m)
        for start in range(0, m, batch_size):
            batch_idx = idx[start : start + batch_size]
            X_batch = Xb[batch_idx]
            y_batch = y[batch_idx]
            mb = X_batch.shape[0]
            pred = X_batch @ beta
            err = pred - y_batch
            grad = X_batch.T @ err / mb
            beta -= learning_rate * grad
        pred_full = Xb @ beta
        loss = mse_loss(pred_full, y)
        losses.append(loss)
        if epoch > 0 and abs(losses[-2] - losses[-1]) < tol:
            break

    return beta, losses


def run_linear_regression_pipeline(
    X_input: Any,
    y_input: Any,
    method: str = "all",  # "ls" | "bgd" | "sgd" | "mbgd" | "all"
    batch_size: int = 16,
    normalize: bool = True,
    bgd_lr: float = 0.05,
    bgd_epochs: int = 2000,
    sgd_lr: float = 0.01,
    sgd_epochs: int = 50,
    mbgd_lr: float = 0.02,
    mbgd_epochs: int = 300,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """统一线性回归入口：可选最小二乘/梯度下降方法。"""
    X_arr = np.asarray(X_input, dtype=np.float64)
    y_arr = np.asarray(y_input, dtype=np.float64).ravel()
    if normalize:
        X_arr, _, _ = normalize_features(X_arr)

    if method not in {"ls", "bgd", "sgd", "mbgd", "all"}:
        raise ValueError("method 必须是 ls/bgd/sgd/mbgd/all")

    results: Dict[str, Any] = {"method": method}
    methods_to_run = ["ls", "bgd", "sgd", "mbgd"] if method == "all" else [method]

    if "ls" in methods_to_run:
        beta_ls = least_squares(X_arr, y_arr)
        pred_ls = predict_linear(X_arr, beta_ls)
        results["ls_beta"] = beta_ls
        results["ls_mse"] = float(np.mean((pred_ls - y_arr) ** 2))

    if "bgd" in methods_to_run:
        beta_bgd, losses_bgd = batch_gradient_descent(
            X_arr, y_arr, learning_rate=bgd_lr, n_epochs=bgd_epochs, tol=tol
        )
        pred_bgd = predict_linear(X_arr, beta_bgd)
        results["bgd_beta"] = beta_bgd
        results["bgd_losses"] = losses_bgd
        results["bgd_mse"] = float(np.mean((pred_bgd - y_arr) ** 2))

    if "sgd" in methods_to_run:
        beta_sgd, losses_sgd = stochastic_gradient_descent(
            X_arr, y_arr, learning_rate=sgd_lr, n_epochs=sgd_epochs, tol=tol
        )
        pred_sgd = predict_linear(X_arr, beta_sgd)
        results["sgd_beta"] = beta_sgd
        results["sgd_losses"] = losses_sgd
        results["sgd_mse"] = float(np.mean((pred_sgd - y_arr) ** 2))

    if "mbgd" in methods_to_run:
        beta_mbgd, losses_mbgd = mini_batch_gradient_descent(
            X_arr,
            y_arr,
            learning_rate=mbgd_lr,
            batch_size=batch_size,
            n_epochs=mbgd_epochs,
            tol=tol,
        )
        pred_mbgd = predict_linear(X_arr, beta_mbgd)
        results["mbgd_beta"] = beta_mbgd
        results["mbgd_losses"] = losses_mbgd
        results["mbgd_mse"] = float(np.mean((pred_mbgd - y_arr) ** 2))

    return results


# -----------------------------------------------------------------------------
# 主程序：训练、画图
# -----------------------------------------------------------------------------
def main():
    print("X shape:", X.shape, "y shape:", y_raw.shape)
    result = run_linear_regression_pipeline(
        X, y_raw, method="all", batch_size=16, normalize=False
    )

    # 最小二乘
    beta_ls = result["ls_beta"]
    y_pred_ls = predict_linear(X, beta_ls)
    print("最小二乘 beta:", beta_ls)
    print("最小二乘 MSE:", result["ls_mse"])

    plot_prediction(y_raw, y_pred_ls, title="最小二乘：真实 vs 预测")
    plt.savefig("plot_least_squares.png", dpi=150)
    if "--no-show" not in sys.argv:
        plt.show()
    else:
        plt.close()

    # 三种梯度下降
    bgd_beta, bgd_losses = result["bgd_beta"], result["bgd_losses"]
    sgd_beta, sgd_losses = result["sgd_beta"], result["sgd_losses"]
    mbgd_beta, mbgd_losses = result["mbgd_beta"], result["mbgd_losses"]

    y_bgd = predict_linear(X, bgd_beta)
    y_sgd = predict_linear(X, sgd_beta)
    y_mbgd = predict_linear(X, mbgd_beta)

    # 三种方法的损失曲线合并到一张图
    plot_combined_loss_curves(bgd_losses, sgd_losses, mbgd_losses)
    plt.savefig("plot_loss_combined.png", dpi=150)
    if "--no-show" not in sys.argv:
        plt.show()
    else:
        plt.close()

    # 三种方法的预测散点放在同一行的三个子图中
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, y_pred, title, color in (
        (axes[0], y_bgd, "BGD：预测 vs 真实", "C0"),
        (axes[1], y_sgd, "SGD：预测 vs 真实", "C1"),
        (axes[2], y_mbgd, "Mini-batch：预测 vs 真实", "C2"),
    ):
        ax.scatter(y_raw, y_pred, alpha=0.6, edgecolors="k", linewidths=0.3, c=color)
        lo = min(y_raw.min(), y_pred.min())
        hi = max(y_raw.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=2)
        ax.set_xlabel("真实 y")
        ax.set_ylabel("预测 y_pred")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig("plot_predictions_combined.png", dpi=150)
    if "--no-show" not in sys.argv:
        plt.show()
    else:
        plt.close()

    print("BGD MSE:", result["bgd_mse"])
    print("SGD MSE:", result["sgd_mse"])
    print("Mini-batch MSE:", result["mbgd_mse"])


if __name__ == "__main__":
    main()
