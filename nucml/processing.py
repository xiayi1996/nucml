"""Utility functions for processing nucml's various datasets."""

import numpy as np
import pandas as pd
from joblib import load
from scipy.optimize import curve_fit
from sklearn import preprocessing

from nucml.general_utilities import func

pd.options.mode.chained_assignment = None  # default='warn'


def _fit_curve_function_to_numerical_cols(fit_df):
    # 对每个数值列分别拟合一个简单线性函数。AME/核素表按 A 排序后，
    # 相邻同位素的核性质通常具有局部连续性，这里用拟合参数为后续外推缺失值做准备。
    col_params = {}
    guess = (0.5, 0.5)
    for col in fit_df.select_dtypes(np.number).columns:
        if len(fit_df[col].dropna()) <= 1:  # SHOULD IT BE 0?
            continue

        # x 使用当前重置后的行索引，y 使用非空观测值；这样无需假设 A 连续，
        # 也能在每个元素内部获得一个可用于缺失点的局部趋势。
        x = fit_df[col].dropna().index.astype(float).values
        y = fit_df[col].dropna().values
        # curve_fit 返回优化参数和协方差；这里只需要 func(x, c, d) 的 c、d。
        params = curve_fit(func, x, y, guess)
        col_params[col] = params[0]
    return col_params


def _interpolate_numerical_using_params(fit_df_original, col_params):
    # 使用上一步按列得到的拟合参数，只填补原始表中仍为 NaN 的位置；
    # 已有实验/评价值保持不变，避免外推结果覆盖真实数据。
    for col in col_params.keys():
        # 缺失值所在的索引用作线性函数的 x 坐标。
        x = fit_df_original[pd.isnull(fit_df_original[col])].index.astype(float).values
        fit_df_original[col][x] = func(x, *col_params[col])
    return fit_df_original


def impute_values(df):
    """Imputes feature values using linear interpolation element-wise.

    The passed dataframe must contain both the number of protons and mass number as "Z" and "A" respetively.

    Args:
        df (pd.DataFrame): DataFrame to impute values off. All missing values will be filled.

    Returns:
        pd.DataFrame: New imputed DataFrame.
    """
    # 按元素 Z 分组补全。先在每个元素内部按质量数 A 排序做 pandas 插值，
    # 再对仍缺失的数值列做简单曲线外推；这样不会把不同元素的核性质混在一起。
    for i in range(0, 119):
        df[df["Z"] == i] = df[df["Z"] == i].sort_values(by="A").interpolate()

        if len(df[df["Z"] == i]) <= 1:
            continue

        # 重置索引后，拟合函数的 x 轴表示该元素内部的同位素顺序。
        # copy() 用于隔离临时计算，最后再把补全结果写回原 DataFrame。
        fit_df_original = df[df["Z"] == i].sort_values(by="A").reset_index(drop=True).copy()
        fit_df = fit_df_original.copy()

        col_params = _fit_curve_function_to_numerical_cols(fit_df)
        fit_df_original = _interpolate_numerical_using_params(fit_df_original, col_params)
        df[df["Z"] == i] = fit_df_original.values

    return df


scalers = {
    "poweryeo": preprocessing.PowerTransformer().fit,
    "standard": preprocessing.StandardScaler().fit,
    "minmax": preprocessing.MinMaxScaler().fit,
    "maxabs": preprocessing.MaxAbsScaler().fit,
    'robust': preprocessing.RobustScaler().fit,
    'quantilenormal': preprocessing.QuantileTransformer(output_distribution='normal').fit
}


def normalize_features(df, to_scale, scaling_type="standard", scaler_dir=None):
    """Apply a transformer or normalizer to a set of specific features in the provided dataframe.

    Args:
        df (pd.DataFrame): DataFrame to normalize/transform.
        to_scale (list): List of columns to apply the normalization to.
        scaling_type (str): Scaling or transformer to use. Options include "poweryeo", "standard",
            "minmax", "maxabs", "robust", and "quantilenormal". See the scikit-learn documentation
            for more information on each of these.
        scaler_dir (str): Path-like string to a previously saved scaler. If provided, this overides
            any other parameter by loading the scaler from the provided path and using it to
            transform the provided dataframe. Defaults to None.

    Returns:
        object: Scikit-learn scaler object.
    """
    scalers = {
        "poweryeo": preprocessing.PowerTransformer(),
        "standard": preprocessing.StandardScaler(),
        "minmax": preprocessing.MinMaxScaler(),
        "maxabs": preprocessing.MaxAbsScaler(),
        'robust': preprocessing.RobustScaler(),
        'quantilenormal': preprocessing.QuantileTransformer(output_distribution='normal'),
    }
    if scaler_dir is not None:
        # 推理或复现实验时应加载训练阶段保存的 scaler，保证特征空间一致。
        scaler_object = load(open(scaler_dir, 'rb'))
    else:
        if scaling_type not in scalers.keys():
            raise ValueError(f"Scaling type not supported. Only {list(scalers.keys())} are supported.")
        # 这里只 fit，不直接 transform；调用方负责把同一个 scaler 应用于训练集、
        # 测试集以及后续推理数据，避免不同数据切片使用不同归一化参数。
        scaler_fn = scalers[scaling_type]
        scaler_object = scaler_fn.fit(df[to_scale])
    return scaler_object
