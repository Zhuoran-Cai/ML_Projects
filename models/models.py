from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def save_model_bundle(
    bundle: Dict[str, Any],
    algorithm: str,
    dataset: str,
    models_dir: str | Path = "models",
) -> Path:
    """
    保存模型及其元数据。
    文件命名：算法_数据_日期.pkl（如 svm_titanic_20260421.pkl）
    """
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now().strftime("%Y%m%d")
    out_path = out_dir / f"{algorithm}_{dataset}_{date_str}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(bundle, f)
    return out_path


def load_model_bundle(model_path: str | Path) -> Dict[str, Any]:
    """按路径读取模型包。"""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def load_latest_model_bundle(
    algorithm: str,
    dataset: str,
    models_dir: str | Path = "models",
) -> Dict[str, Any]:
    """读取指定算法+数据集的最近一个模型包。"""
    base = Path(models_dir)
    candidates = sorted(base.glob(f"{algorithm}_{dataset}_*.pkl"))
    if not candidates:
        raise FileNotFoundError(
            f"未找到模型文件：{algorithm}_{dataset}_*.pkl（目录: {base.resolve()}）"
        )
    return load_model_bundle(candidates[-1])

