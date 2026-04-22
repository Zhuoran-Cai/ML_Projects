from typing import Iterable, Optional, Tuple

import pandas as pd


def clean_dataframe(
    df: pd.DataFrame,
    label_col: Optional[str] = None,
    feature_cols: Optional[Iterable[str]] = None,
    categorical_cols: Optional[Iterable[str]] = None,
    drop_zero_columns: bool = True,
    outlier_method: str = "replace_mean",  # "replace_mean" | "remove" | "none"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    通用数据清洗函数：
    1) 分离标签列
    2) 删除全零列
    3) 处理异常值（删行或均值替换）
    4) 类别特征 One-Hot
    5) 数值特征 Min-Max 归一化
    """
    # Step 1: 读取/复制数据，确定标签列
    data = df.copy()
    if label_col is None:
        label_col = data.columns[-1]
    if label_col not in data.columns:
        raise ValueError(f"label_col '{label_col}' 不在数据列中。")

    # Step 2: 分离标签列与特征列（标签列不能作为特征）
    y = data[label_col].copy()
    if feature_cols is None:
        feature_cols = [c for c in data.columns if c != label_col]
    else:
        feature_cols = list(feature_cols)
    X = data[list(feature_cols)].copy()

    # Step 3: 删除全零列（可选）
    if drop_zero_columns:
        zero_cols = []
        for col in X.columns:
            s = pd.to_numeric(X[col], errors="coerce")
            if s.notna().all() and (s == 0).all():
                zero_cols.append(col)
        if zero_cols:
            X = X.drop(columns=zero_cols)

    # Step 4: 区分类别特征和数值特征
    if categorical_cols is None:
        categorical_cols = [
            c for c in X.columns if str(X[c].dtype) in {"object", "category", "bool"}
        ]
    else:
        categorical_cols = list(categorical_cols)
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    # Step 5: 异常值处理（IQR）
    if outlier_method not in {"replace_mean", "remove", "none"}:
        raise ValueError("outlier_method 只能是 'replace_mean'、'remove' 或 'none'。")

    if outlier_method in {"replace_mean", "remove"} and numeric_cols:
        keep_mask = pd.Series(True, index=X.index)
        for col in numeric_cols:
            s = pd.to_numeric(X[col], errors="coerce")
            q1 = s.quantile(0.25)
            q3 = s.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            in_range = s.between(lower, upper) | s.isna()

            if outlier_method == "remove":
                keep_mask = keep_mask & in_range
            else:
                s.loc[~in_range] = pd.NA
                X[col] = s

        if outlier_method == "remove":
            X = X.loc[keep_mask]
            y = y.loc[keep_mask]

    # Step 6: 数值列缺失值填充 + Min-Max 归一化
    for col in numeric_cols:
        s = pd.to_numeric(X[col], errors="coerce")
        s = s.fillna(s.mean())
        col_min, col_max = s.min(), s.max()
        X[col] = 0.0 if col_max == col_min else (s - col_min) / (col_max - col_min)

    # Step 7: 类别特征 One-Hot
    if categorical_cols:
        X_cat = pd.get_dummies(X[categorical_cols].fillna("missing"), drop_first=False)
        X = pd.concat([X[numeric_cols], X_cat], axis=1)
    else:
        X = X[numeric_cols]

    # Step 8: 对齐标签索引并返回
    y = y.loc[X.index]
    return X, y


def clean_csv(
    csv_path: str,
    label_col: Optional[str] = None,
    feature_cols: Optional[Iterable[str]] = None,
    categorical_cols: Optional[Iterable[str]] = None,
    drop_zero_columns: bool = True,
    outlier_method: str = "replace_mean",
    encoding: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """读取 CSV 并执行清洗。"""
    # Step 1: 读取 CSV 数据
    df = pd.read_csv(csv_path, encoding=encoding)
    # Step 2: 调用统一清洗入口
    return clean_dataframe(
        df=df,
        label_col=label_col,
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        drop_zero_columns=drop_zero_columns,
        outlier_method=outlier_method,
    )
