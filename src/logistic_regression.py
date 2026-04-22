from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_sklearn_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_iter: int = 1000,
    random_state: int = 42,
) -> LogisticRegression:
    """
    训练 sklearn 逻辑回归模型。
    输入应为已清洗和特征工程后的数据。
    """
    model = LogisticRegression(max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_sklearn_model(
    model: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
) -> float:
    """评估 sklearn 逻辑回归准确率。"""
    y_pred = model.predict(X)
    return accuracy_score(y, y_pred)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """数值稳定的 Sigmoid。"""
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def compute_loss(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    l2_lambda: float,
) -> float:
    """计算带 L2 正则项的逻辑回归损失。"""
    m = X.shape[0]
    z = X @ w + b
    p = sigmoid(z)
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    reg_loss = (l2_lambda / (2 * m)) * np.sum(w * w)
    return data_loss + reg_loss


def train_manual_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.05,
    epochs: int = 200,
    batch_size: int = 64,
    l2_lambda: float = 0.01,
    random_state: int = 42,
) -> Tuple[np.ndarray, float, List[float]]:
    """
    手写 Mini-batch 逻辑回归训练。
    返回 w, b, loss_history。
    """
    rng = np.random.default_rng(random_state)
    m, n = X_train.shape
    w = np.zeros(n, dtype=np.float64)
    b = 0.0
    loss_history: List[float] = []

    for _ in range(epochs):
        indices = rng.permutation(m)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]
            m_batch = X_batch.shape[0]

            z = X_batch @ w + b
            p = sigmoid(z)
            error = p - y_batch

            grad_w = (X_batch.T @ error) / m_batch + (l2_lambda / m_batch) * w
            grad_b = np.mean(error)

            w -= lr * grad_w
            b -= lr * grad_b

            loss_history.append(compute_loss(X_train, y_train, w, b, l2_lambda))

    return w, b, loss_history


def predict_manual(
    X: np.ndarray,
    w: np.ndarray,
    b: float,
    threshold: float = 0.5,
) -> np.ndarray:
    """手写模型预测。"""
    y_prob = sigmoid(X @ w + b)
    return (y_prob >= threshold).astype(int)


def evaluate_manual_model(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    threshold: float = 0.5,
) -> float:
    """评估手写逻辑回归准确率。"""
    y_pred = predict_manual(X, w, b, threshold=threshold)
    return accuracy_score(y, y_pred)


def plot_loss_curve(loss_history: List[float], title: str = "Logistic Regression Loss") -> None:
    """绘制损失曲线。"""
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history)
    plt.title(title)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_logistic_regression_pipeline(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    manual_lr: float = 0.05,
    manual_epochs: int = 200,
    manual_batch_size: int = 64,
    manual_l2_lambda: float = 0.01,
    random_state: int = 42,
    plot_manual_loss: bool = True,
) -> Dict[str, Any]:
    """
    逻辑回归统一训练入口（对应作业要求）：
    1) 输入已清洗好的 X_train, y_train, X_test, y_test
    2) 训练并评估 sklearn LogisticRegression
    3) 训练并评估手写 mini-batch + L2，并记录/可视化 loss
    """
    X_train_np = np.asarray(X_train, dtype=np.float64)
    X_test_np = np.asarray(X_test, dtype=np.float64)
    y_train_np = np.asarray(y_train, dtype=np.float64).ravel()
    y_test_np = np.asarray(y_test, dtype=np.float64).ravel()

    # 1) sklearn 逻辑回归训练与测试
    sklearn_model = train_sklearn_logistic_regression(
        X_train=X_train_np,
        y_train=y_train_np,
        max_iter=1000,
        random_state=random_state,
    )
    sklearn_test_acc = evaluate_sklearn_model(sklearn_model, X_test_np, y_test_np)

    # 2) 手写 mini-batch + L2 训练与测试
    w, b, loss_history = train_manual_logistic_regression(
        X_train=X_train_np,
        y_train=y_train_np,
        lr=manual_lr,
        epochs=manual_epochs,
        batch_size=manual_batch_size,
        l2_lambda=manual_l2_lambda,
        random_state=random_state,
    )
    manual_test_acc = evaluate_manual_model(X_test_np, y_test_np, w, b)

    if plot_manual_loss:
        plot_loss_curve(loss_history, title="Mini-batch Logistic Regression Loss")

    print(f"sklearn-测试集准确率: {sklearn_test_acc:.6f}")
    print(f"手写Mini-batch+L2-测试集准确率: {manual_test_acc:.6f}")

    return {
        "sklearn_model": sklearn_model,
        "sklearn_test_accuracy": sklearn_test_acc,
        "manual_weights": w,
        "manual_bias": b,
        "manual_loss_history": loss_history,
        "manual_test_accuracy": manual_test_acc,
    }
