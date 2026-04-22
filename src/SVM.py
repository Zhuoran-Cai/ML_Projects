from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC

try:
    from models.models import (
        load_latest_model_bundle,
        load_model_bundle,
        save_model_bundle,
    )
except ImportError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from models.models import (
        load_latest_model_bundle,
        load_model_bundle,
        save_model_bundle,
    )

try:
    from src.data_preprocess import clean_dataframe
except ImportError:
    from data_preprocess import clean_dataframe


def _drop_named_zero_columns(df: pd.DataFrame) -> pd.DataFrame:
    """兼容 Titanic 常见冗余列：zero / zero.*。"""
    zero_cols = [c for c in df.columns if c == "zero" or c.startswith("zero.")]
    return df.drop(columns=zero_cols, errors="ignore")


def _resolve_target_col(df: pd.DataFrame, target_col: Optional[str]) -> str:
    if target_col and target_col in df.columns:
        return target_col
    for cand in ("Survived", "survived", "2urvived"):
        if cand in df.columns:
            return cand
    return df.columns[-1]


def run_svm_pipeline(
    train_path: str | None = None,
    test_path: str | None = None,
    target_col: Optional[str] = None,
    feature_cols: Optional[Iterable[str]] = None,
    kernel: str = "rbf",
    c: float = 1.0,
    gamma: str | float = "scale",
    save_model: bool = True,
    dataset_name: str = "titanic",
    models_dir: str | Path = "models",
) -> Dict[str, Any]:
    """
    用 SVM 做 Titanic 存活预测。
    数据清理直接复用 data_preprocess.clean_dataframe，不重复实现清理逻辑。
    """
    root_dir = Path(__file__).resolve().parents[1]
    default_train = root_dir / "data" / "titanic" / "titanic_train_knn.csv"
    default_test = root_dir / "data" / "titanic" / "titanic_test_knn.csv"
    train_df = _drop_named_zero_columns(pd.read_csv(train_path or default_train))
    test_df = _drop_named_zero_columns(pd.read_csv(test_path or default_test))

    label = _resolve_target_col(train_df, target_col)

    X_train_df, y_train_s = clean_dataframe(
        train_df,
        label_col=label,
        feature_cols=feature_cols,
    )
    X_test_df, y_test_s = clean_dataframe(
        test_df,
        label_col=label,
        feature_cols=feature_cols,
    )

    # one-hot 后按训练集列对齐，保证维度一致
    X_test_df = X_test_df.reindex(columns=X_train_df.columns, fill_value=0.0)

    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)
    y_train = y_train_s.to_numpy()
    y_test = y_test_s.to_numpy()

    model = SVC(kernel=kernel, C=c, gamma=gamma)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))

    model_path = None
    if save_model:
        bundle = {
            "model": model,
            "target_col": label,
            "feature_columns": list(X_train_df.columns),
            "algorithm": "svm",
            "dataset": dataset_name,
            "kernel": kernel,
            "c": c,
            "gamma": gamma,
        }
        model_path = save_model_bundle(
            bundle=bundle,
            algorithm="svm",
            dataset=dataset_name,
            models_dir=models_dir,
        )

    print(f"SVM 测试集准确率: {test_acc:.6f}")
    if model_path is not None:
        print(f"SVM 模型已保存: {model_path}")
    return {
        "model": model,
        "test_accuracy": test_acc,
        "y_pred": y_pred,
        "y_test": y_test,
        "target_col": label,
        "feature_dim": X_train.shape[1],
        "model_path": str(model_path) if model_path is not None else None,
    }


def test_with_saved_svm(
    test_path: str | None = None,
    model_path: str | Path | None = None,
    dataset_name: str = "titanic",
    models_dir: str | Path = "models",
) -> Dict[str, Any]:
    """
    直接加载已保存 SVM 模型并在测试集上评估，便于测试阶段复用。
    """
    root_dir = Path(__file__).resolve().parents[1]
    default_test = root_dir / "data" / "titanic" / "titanic_test_knn.csv"
    test_df = _drop_named_zero_columns(pd.read_csv(test_path or default_test))

    if model_path is None:
        bundle = load_latest_model_bundle("svm", dataset_name, models_dir=models_dir)
    else:
        bundle = load_model_bundle(model_path)

    model = bundle["model"]
    target_col = bundle["target_col"]
    feature_columns = bundle["feature_columns"]

    X_test_df, y_test_s = clean_dataframe(test_df, label_col=target_col)
    X_test_df = X_test_df.reindex(columns=feature_columns, fill_value=0.0)
    X_test = X_test_df.to_numpy(dtype=float)
    y_test = y_test_s.to_numpy()

    y_pred = model.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    print(f"加载已保存模型测试准确率: {test_acc:.6f}")
    return {"test_accuracy": test_acc, "n_test": len(y_test)}


def main() -> None:
    run_svm_pipeline()


if __name__ == "__main__":
    main()
