import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def validate_and_load(file_path):
    df = pd.read_excel(file_path, sheet_name=0)

    if 'y' not in df.columns:
        raise ValueError("Excel 文件中未找到必需的 'y' 列，请确保数据包含 'y' 列。")

    has_date = 'date' in df.columns
    y = df['y'].values.astype(np.float64)

    if np.any(np.isnan(y)):
        raise ValueError("'y' 列包含缺失值，请处理后重新上传。")

    if not np.all(np.isfinite(y)):
        raise ValueError("'y' 列包含非有限值（如 inf），请检查数据。")

    dates = None
    if has_date:
        dates = df['date'].values

    return y, dates, has_date


def create_supervised_samples(y, window_size):
    X, y_target = [], []
    for i in range(len(y) - window_size):
        X.append(y[i:i + window_size])
        y_target.append(y[i + window_size])
    return np.array(X, dtype=np.float64), np.array(y_target, dtype=np.float64)


def split_train_test(y, dates, test_ratio=0.2):
    n = len(y)
    split_idx = int(n * (1 - test_ratio))
    if split_idx < 2:
        raise ValueError("训练集太少，请确保数据量足够。")
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    dates_train = dates[:split_idx] if dates is not None else None
    dates_test = dates[split_idx:] if dates is not None else None
    return y_train, y_test, dates_train, dates_test, split_idx


def fit_scaler(y_train):
    scaler = StandardScaler()
    scaler.fit(y_train.reshape(-1, 1))
    return scaler


def transform_y(scaler, y):
    return scaler.transform(y.reshape(-1, 1)).flatten()


def inverse_transform_y(scaler, y):
    return scaler.inverse_transform(y.reshape(-1, 1)).flatten()


def compute_window_size(n_samples):
    if n_samples >= 500:
        return 96
    elif n_samples >= 200:
        return 48
    elif n_samples >= 100:
        return 24
    elif n_samples >= 50:
        return 12
    else:
        return max(6, n_samples // 5)


def get_model_config(n_samples, window_size):
    if n_samples >= 500:
        return {
            'patch_len': 16,
            'stride': 8,
            'd_model': 64,
            'n_heads': 4,
            'd_ff': 128,
            'num_layers': 3,
            'dropout': 0.1,
            'head_dropout': 0.1,
        }
    elif n_samples >= 200:
        return {
            'patch_len': min(12, window_size // 2),
            'stride': min(6, window_size // 4),
            'd_model': 32,
            'n_heads': 4,
            'd_ff': 64,
            'num_layers': 2,
            'dropout': 0.15,
            'head_dropout': 0.1,
        }
    elif n_samples >= 100:
        return {
            'patch_len': min(8, window_size // 2),
            'stride': min(4, window_size // 3),
            'd_model': 16,
            'n_heads': 2,
            'd_ff': 32,
            'num_layers': 1,
            'dropout': 0.2,
            'head_dropout': 0.15,
        }
    else:
        patch_len = min(4, max(2, window_size // 3))
        stride = max(1, patch_len // 2)
        return {
            'patch_len': patch_len,
            'stride': stride,
            'd_model': 8,
            'n_heads': 2,
            'd_ff': 16,
            'num_layers': 1,
            'dropout': 0.3,
            'head_dropout': 0.2,
        }
