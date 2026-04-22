from __future__ import annotations

"""
main.py 统一调度入口（主要负责“调用 src 算法”，不重复实现算法本体）：
1) 解析命令行参数：--algo --data --process
2) 根据任务路由到 src 中对应算法或封装函数
3) 补充数据加载/HOG特征/结果保存等工程性流程
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from models.models import save_model_bundle
from src.KNN import (
    knn_predict_from_dist2,
    run_knn_pipeline,
    squared_dist_matrix,
)
from src.SVM import run_svm_pipeline
from src.data_preprocess import clean_dataframe
from src.linear_regression import (
    batch_gradient_descent,
    least_squares,
    mini_batch_gradient_descent,
    normalize_features,
    predict_linear,
    stochastic_gradient_descent,
)
from src.logistic_regression import run_logistic_regression_pipeline

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_HOUSE_CSV = ROOT_DIR / "data" / "house" / "house_data.csv"
DEFAULT_TITANIC_TRAIN = ROOT_DIR / "data" / "titanic" / "titanic_train_knn.csv"
DEFAULT_TITANIC_TEST = ROOT_DIR / "data" / "titanic" / "titanic_test_knn.csv"


# ----------------------------- 结果序列化与落盘 -----------------------------
def _to_builtin(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    return obj


def _save_result(result: Dict[str, Any], algo: str, data: str, process: str, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = results_dir / f"{algo}_{data}_{process}_{ts}.json"
    out_path.write_text(json.dumps(_to_builtin(result), ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def _save_result_log(
    payload: Dict[str, Any],
    algo: str,
    data: str,
    results_dir: Path,
) -> Path:
    """
    保存测试日志，命名与 models 一致：算法_数据_日期.log
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    log_path = results_dir / f"{algo}_{data}_{date_str}.log"
    lines = [
        f"time: {payload.get('timestamp')}",
        f"algo: {payload.get('algo')}",
        f"data: {payload.get('data')}",
        f"process: {payload.get('process')}",
        f"model_path: {payload.get('model_path')}",
        "",
        "[params]",
        json.dumps(_to_builtin(payload.get("params", {})), ensure_ascii=False, indent=2),
        "",
        "[result]",
        json.dumps(_to_builtin(payload.get("result", {})), ensure_ascii=False, indent=2),
        "",
    ]
    log_path.write_text("\n".join(lines), encoding="utf-8")
    return log_path


def _save_result_plot(
    result: Dict[str, Any],
    algo: str,
    data: str,
    results_dir: Path,
) -> Path | None:
    """
    保存结果图，命名与 models 一致：算法_数据_日期.png
    自动提取 result 中的数值型指标绘制柱状图。
    """
    numeric_items = []
    for k, v in result.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            numeric_items.append((k, float(v)))
    if not numeric_items:
        return None

    results_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    plot_path = results_dir / f"{algo}_{data}_{date_str}.png"

    keys = [x[0] for x in numeric_items]
    vals = [x[1] for x in numeric_items]
    plt.figure(figsize=(max(6, len(keys) * 1.2), 4.5))
    bars = plt.bar(range(len(keys)), vals, color="C0", alpha=0.85)
    plt.xticks(range(len(keys)), keys, rotation=30, ha="right")
    plt.ylabel("Value")
    plt.title(f"{algo.upper()} on {data} (metrics)")
    for bar, val in zip(bars, vals):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    return plot_path


# ----------------------------- Titanic 通用小工具 -----------------------------
def _drop_zero_columns(df: pd.DataFrame) -> pd.DataFrame:
    zero_cols = [c for c in df.columns if c == "zero" or c.startswith("zero.")]
    return df.drop(columns=zero_cols, errors="ignore")


def _align_clean_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train_df, y_train_s = clean_dataframe(train_df, label_col=label_col)
    X_test_df, y_test_s = clean_dataframe(test_df, label_col=label_col)
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0.0)
    return (
        X_train_df.to_numpy(dtype=np.float64),
        y_train_s.to_numpy(),
        X_test_df.to_numpy(dtype=np.float64),
        y_test_s.to_numpy(),
    )


def _resolve_titanic_label_col(df: pd.DataFrame, target_col: str | None) -> str:
    if target_col and target_col in df.columns:
        return target_col
    for cand in ("Survived", "survived", "2urvived"):
        if cand in df.columns:
            return cand
    return df.columns[-1]


# ----------------------------- 图像数据与特征处理 -----------------------------
def _load_mnist_or_cifar(data_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    try:
        from tensorflow.keras.datasets import cifar10, mnist
    except Exception:  # pragma: no cover
        # 无 tensorflow 时，mnist 任务降级到 sklearn 自带 digits（8x8）以便快速跑通。
        # cifar10 仍需要 tensorflow 数据接口。
        if data_name == "mnist":
            from sklearn.datasets import load_digits
            from sklearn.model_selection import train_test_split

            digits = load_digits()
            x = digits.images.astype(np.float64)
            y = digits.target.astype(np.int64)
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=0.25,
                random_state=42,
                stratify=y,
            )
            return x_train, y_train, x_test, y_test
        raise RuntimeError("加载 cifar10 需要 tensorflow，请先安装。")

    if data_name == "mnist":
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
    elif data_name == "cifar10":
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        y_train = y_train.ravel()
        y_test = y_test.ravel()
    else:
        raise ValueError("data_name 仅支持 mnist 或 cifar10")
    return x_train, y_train, x_test, y_test


def _extract_hog_features(images: np.ndarray) -> np.ndarray:
    try:
        from skimage.color import rgb2gray
        from skimage.feature import hog
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("HOG 特征需要 scikit-image，请先安装。") from exc

    feats = []
    for img in images:
        if img.ndim == 3:
            gray = rgb2gray(img)
        else:
            gray = img
        feat = hog(
            gray,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        feats.append(feat.astype(np.float64))
    return np.vstack(feats)


def _prepare_binary_subset(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_a: int,
    class_b: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tr_mask = (y_train == class_a) | (y_train == class_b)
    te_mask = (y_test == class_a) | (y_test == class_b)
    x_tr = x_train[tr_mask]
    y_tr = (y_train[tr_mask] == class_b).astype(np.int64)
    x_te = x_test[te_mask]
    y_te = (y_test[te_mask] == class_b).astype(np.int64)
    return x_tr, y_tr, x_te, y_te


# ----------------------------- 各任务执行函数（调用 src） -----------------------------
def _run_linear_house(args: argparse.Namespace) -> Dict[str, Any]:
    """a. 线性回归做房价训练+预测。"""
    house_path = Path(args.train_path) if args.train_path else DEFAULT_HOUSE_CSV
    df = pd.read_csv(house_path)
    label_col = args.target_col or df.columns[-1]
    X_df, y_s = clean_dataframe(df, label_col=label_col)
    X = X_df.to_numpy(dtype=np.float64)
    y = y_s.to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed
    )
    X_train_norm, mean, std = normalize_features(X_train)
    X_test_norm = (X_test - mean) / std

    method = args.method
    if method == "ls":
        beta = least_squares(X_train_norm, y_train)
    elif method == "bgd":
        beta, _ = batch_gradient_descent(X_train_norm, y_train, learning_rate=args.lr)
    elif method == "sgd":
        beta, _ = stochastic_gradient_descent(X_train_norm, y_train, learning_rate=args.lr)
    elif method == "mbgd":
        beta, _ = mini_batch_gradient_descent(
            X_train_norm,
            y_train,
            learning_rate=args.lr,
            batch_size=args.batch_size,
        )
    else:
        raise ValueError("linear 任务 method 仅支持 ls/bgd/sgd/mbgd")

    y_pred = predict_linear(X_test_norm, beta)
    mse = float(np.mean((y_pred - y_test) ** 2))
    return {
        "task": "house_price_regression",
        "method": method,
        "mse": mse,
        "n_test": len(y_test),
        "_model_bundle": {
            "algorithm": "linear",
            "dataset": "house",
            "method": method,
            "target_col": label_col,
            "feature_columns": list(X_df.columns),
            "beta": beta,
            "norm_mean": mean,
            "norm_std": std,
        },
    }


def _run_titanic_knn(args: argparse.Namespace) -> Dict[str, Any]:
    """b-1. KNN 做 Titanic 二分类。"""
    train_path = args.train_path or str(DEFAULT_TITANIC_TRAIN)
    test_path = args.test_path or str(DEFAULT_TITANIC_TEST)
    best_k, best_acc = run_knn_pipeline(
        train_path=train_path,
        test_path=test_path,
        target_col=args.target_col or "2urvived",
        k_min=args.k_min,
        k_max=args.k_max,
    )
    train_df = _drop_zero_columns(pd.read_csv(train_path))
    test_df = _drop_zero_columns(pd.read_csv(test_path))
    label = _resolve_titanic_label_col(train_df, args.target_col)
    X_tr, y_tr, _, _ = _align_clean_train_test(train_df, test_df, label)
    knn_model = KNeighborsClassifier(n_neighbors=best_k)
    knn_model.fit(X_tr, y_tr)
    return {
        "task": "titanic_binary_knn",
        "best_k": best_k,
        "best_accuracy": float(best_acc),
        "_model_bundle": {
            "algorithm": "knn",
            "dataset": "titanic",
            "model": knn_model,
            "k": best_k,
            "target_col": label,
        },
    }


def _run_titanic_logistic(args: argparse.Namespace) -> Dict[str, Any]:
    """c-1. 逻辑回归做 Titanic 二分类。"""
    train_path = Path(args.train_path) if args.train_path else DEFAULT_TITANIC_TRAIN
    test_path = Path(args.test_path) if args.test_path else DEFAULT_TITANIC_TEST
    train_df = _drop_zero_columns(pd.read_csv(train_path))
    test_df = _drop_zero_columns(pd.read_csv(test_path))
    label = _resolve_titanic_label_col(train_df, args.target_col)
    X_tr, y_tr, X_te, y_te = _align_clean_train_test(train_df, test_df, label)
    res = run_logistic_regression_pipeline(X_tr, y_tr, X_te, y_te, plot_manual_loss=False)
    return {
        "task": "titanic_binary_logistic",
        "sklearn_test_accuracy": float(res["sklearn_test_accuracy"]),
        "manual_test_accuracy": float(res["manual_test_accuracy"]),
        "_model_bundle": {
            "algorithm": "logistic",
            "dataset": "titanic",
            "sklearn_model": res["sklearn_model"],
            "manual_weights": res["manual_weights"],
            "manual_bias": res["manual_bias"],
            "target_col": label,
        },
    }


def _run_titanic_svm(args: argparse.Namespace) -> Dict[str, Any]:
    """d-1. SVM 做 Titanic 二分类。"""
    train_path = args.train_path or str(DEFAULT_TITANIC_TRAIN)
    test_path = args.test_path or str(DEFAULT_TITANIC_TEST)
    res = run_svm_pipeline(
        train_path=train_path,
        test_path=test_path,
        target_col=args.target_col,
        kernel=args.kernel,
        c=args.c,
        save_model=False,
    )
    return {
        "task": "titanic_binary_svm",
        "test_accuracy": float(res["test_accuracy"]),
        "_model_bundle": {
            "algorithm": "svm",
            "dataset": "titanic",
            "model": res["model"],
            "target_col": res["target_col"],
            "kernel": args.kernel,
            "c": args.c,
            "gamma": args.gamma,
        },
    }


def _run_knn_multiclass(args: argparse.Namespace) -> Dict[str, Any]:
    """b-2. KNN 做 MNIST/CIFAR10 的 10 分类。"""
    x_train, y_train, x_test, y_test = _load_mnist_or_cifar(args.data)
    x_train = x_train[: args.max_train]
    y_train = y_train[: args.max_train]
    x_test = x_test[: args.max_test]
    y_test = y_test[: args.max_test]
    X_tr = x_train.reshape(x_train.shape[0], -1).astype(np.float64) / 255.0
    X_te = x_test.reshape(x_test.shape[0], -1).astype(np.float64) / 255.0

    if args.fast_knn:
        model = KNeighborsClassifier(n_neighbors=args.k)
        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        bundle = {
            "algorithm": "knn",
            "dataset": args.data,
            "model": model,
            "k": args.k,
            "mode": "sklearn",
        }
    else:
        dist2 = squared_dist_matrix(X_te, X_tr)
        y_pred = knn_predict_from_dist2(dist2, y_train, args.k)
        bundle = {
            "algorithm": "knn",
            "dataset": args.data,
            "k": args.k,
            "mode": "manual",
            "X_train": X_tr,
            "y_train": y_train,
        }
    acc = float(accuracy_score(y_test, y_pred))
    return {
        "task": f"{args.data}_10class_knn",
        "k": args.k,
        "accuracy": acc,
        "n_test": len(y_test),
        "_model_bundle": bundle,
    }


def _run_binary_hog_logistic_or_svm(args: argparse.Namespace) -> Dict[str, Any]:
    """c-2 / d-2. 基于 HOG 的二分类（MNIST/CIFAR10 指定两类）。"""
    x_train, y_train, x_test, y_test = _load_mnist_or_cifar(args.data)
    x_tr, y_tr, x_te, y_te = _prepare_binary_subset(
        x_train, y_train, x_test, y_test, args.class_a, args.class_b
    )
    x_tr = x_tr[: args.max_train]
    y_tr = y_tr[: args.max_train]
    x_te = x_te[: args.max_test]
    y_te = y_te[: args.max_test]

    X_tr_hog = _extract_hog_features(x_tr)
    X_te_hog = _extract_hog_features(x_te)

    if args.algo == "logistic":
        res = run_logistic_regression_pipeline(
            X_tr_hog,
            y_tr,
            X_te_hog,
            y_te,
            plot_manual_loss=False,
            manual_batch_size=args.batch_size,
        )
        return {
            "task": f"{args.data}_binary_hog_logistic_{args.class_a}_vs_{args.class_b}",
            "sklearn_test_accuracy": float(res["sklearn_test_accuracy"]),
            "manual_test_accuracy": float(res["manual_test_accuracy"]),
            "n_test": len(y_te),
            "_model_bundle": {
                "algorithm": "logistic",
                "dataset": args.data,
                "class_a": args.class_a,
                "class_b": args.class_b,
                "sklearn_model": res["sklearn_model"],
                "manual_weights": res["manual_weights"],
                "manual_bias": res["manual_bias"],
            },
        }

    model = SVC(kernel=args.kernel, C=args.c, gamma=args.gamma)
    model.fit(X_tr_hog, y_tr)
    pred = model.predict(X_te_hog)
    return {
        "task": f"{args.data}_binary_hog_svm_{args.class_a}_vs_{args.class_b}",
        "test_accuracy": float(accuracy_score(y_te, pred)),
        "n_test": len(y_te),
        "_model_bundle": {
            "algorithm": "svm",
            "dataset": args.data,
            "class_a": args.class_a,
            "class_b": args.class_b,
            "model": model,
            "kernel": args.kernel,
            "c": args.c,
            "gamma": args.gamma,
        },
    }


# ----------------------------- 命令行参数定义 -----------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一算法入口：支持 linear/knn/logistic/svm")
    parser.add_argument("--algo", required=True, choices=["linear", "knn", "logistic", "svm"])
    parser.add_argument("--data", required=True, choices=["house", "titanic", "mnist", "cifar10"])
    parser.add_argument("--process", default="train", choices=["train", "test", "train_test"])

    parser.add_argument("--train-path", default=None, help="训练数据路径（CSV）")
    parser.add_argument("--test-path", default=None, help="测试数据路径（CSV）")
    parser.add_argument("--target-col", default=None, help="标签列名")

    parser.add_argument("--method", default="ls", choices=["ls", "bgd", "sgd", "mbgd"])
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--fast-knn", action="store_true", help="mnist/cifar 使用 sklearn KNN 加速")

    parser.add_argument("--class-a", type=int, default=0, help="二分类第一类")
    parser.add_argument("--class-b", type=int, default=1, help="二分类第二类")
    parser.add_argument("--kernel", default="rbf")
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--max-train", type=int, default=3000)
    parser.add_argument("--max-test", type=int, default=1000)

    parser.add_argument("--results-dir", default="results")
    return parser.parse_args()


# ----------------------------- 主调度函数 -----------------------------
def main() -> None:
    """
    主流程：
    - 读取参数
    - 按 algo+data 组合路由到对应任务函数
    - 保存结果到 results 目录
    """
    args = parse_args()

    if args.algo == "linear":
        if args.data != "house":
            raise ValueError("linear 目前仅用于 house 数据（房价回归）。")
        result = _run_linear_house(args)
    elif args.algo == "knn":
        if args.data == "titanic":
            result = _run_titanic_knn(args)
        elif args.data in {"mnist", "cifar10"}:
            result = _run_knn_multiclass(args)
        else:
            raise ValueError("knn 仅支持 titanic/mnist/cifar10。")
    elif args.algo == "logistic":
        if args.data == "titanic":
            result = _run_titanic_logistic(args)
        elif args.data in {"mnist", "cifar10"}:
            result = _run_binary_hog_logistic_or_svm(args)
        else:
            raise ValueError("logistic 仅支持 titanic/mnist/cifar10。")
    elif args.algo == "svm":
        if args.data == "titanic":
            result = _run_titanic_svm(args)
        elif args.data in {"mnist", "cifar10"}:
            result = _run_binary_hog_logistic_or_svm(args)
        else:
            raise ValueError("svm 仅支持 titanic/mnist/cifar10。")
    else:
        raise ValueError("未知 algo")

    model_path = None
    model_bundle = result.pop("_model_bundle", None)
    if model_bundle is not None and args.process in {"train", "train_test"}:
        model_path = save_model_bundle(
            bundle=model_bundle,
            algorithm=args.algo,
            dataset=args.data,
            models_dir="models",
        )

    output = {
        "algo": args.algo,
        "data": args.data,
        "process": args.process,
        "params": vars(args),
        "result": result,
        "model_path": str(model_path) if model_path is not None else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    results_dir = Path(args.results_dir)
    out_path = _save_result(output, args.algo, args.data, args.process, results_dir)
    log_path = _save_result_log(output, args.algo, args.data, results_dir)
    plot_path = _save_result_plot(result, args.algo, args.data, results_dir)

    print(f"运行完成，JSON结果已保存: {out_path}")
    print(f"测试日志已保存: {log_path}")
    if plot_path is not None:
        print(f"结果图已保存: {plot_path}")
    else:
        print("结果图未生成：当前 result 中没有可绘制的数值型指标。")
    print(json.dumps(_to_builtin(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
