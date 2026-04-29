import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.patchtst import PatchTST
from models.informer import Informer
from models.baseline import NaiveBaseline
from data_utils import (
    validate_and_load,
    create_supervised_samples,
    fit_scaler,
    transform_y,
    inverse_transform_y,
    compute_window_size,
    get_model_config,
)
from metrics import compute_all_metrics


def _train_model(model, X_train, y_train, X_val, y_val, device,
                 epochs=100, batch_size=32, lr=1e-3, patience=10):
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    X_t = torch.FloatTensor(X_train).unsqueeze(-1).to(device)
    y_t = torch.FloatTensor(y_train).to(device)
    X_v = torch.FloatTensor(X_val).unsqueeze(-1).to(device)
    y_v = torch.FloatTensor(y_val).to(device)

    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    best_val_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_v)
            val_loss = criterion(val_pred, y_v).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_loss


def _build_patchtst(window_size, config, device):
    model = PatchTST(
        c_in=1,
        seq_len=window_size,
        pred_len=1,
        patch_len=config['patch_len'],
        stride=config['stride'],
        d_model=config['d_model'],
        n_heads=config['n_heads'],
        d_ff=config['d_ff'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        head_dropout=config['head_dropout'],
    )
    return model


def _build_informer(window_size, config, device):
    model = Informer(
        c_in=1,
        seq_len=window_size,
        pred_len=1,
        d_model=config['d_model'],
        n_heads=config['n_heads'],
        d_ff=config['d_ff'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
    )
    return model


def _predict_one_step(model, y_scaled, window_size, scaler, device):
    model.eval()
    last_window = y_scaled[-window_size:]
    x = torch.FloatTensor(last_window).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.no_grad():
        pred_scaled = model(x).cpu().numpy().flatten()[0]
    pred = inverse_transform_y(scaler, np.array([pred_scaled]))[0]
    return pred


def _compute_confidence_interval(model, y_scaled, window_size, scaler, device, n_mc=30):
    model.train()
    preds = []
    last_window = y_scaled[-window_size:]
    x = torch.FloatTensor(last_window).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.no_grad():
        for _ in range(n_mc):
            pred_scaled = model(x).cpu().numpy().flatten()[0]
            preds.append(pred_scaled)
    preds = np.array(preds)
    preds_orig = inverse_transform_y(scaler, preds)
    mean_pred = preds_orig.mean()
    std_pred = preds_orig.std()
    lower = mean_pred - 1.96 * std_pred
    upper = mean_pred + 1.96 * std_pred
    return mean_pred, lower, upper


def train_best_model(y_all, window_size, device='cpu', verbose=True):
    scaler = fit_scaler(y_all)
    y_scaled = transform_y(scaler, y_all)

    n = len(y_scaled)
    if n - window_size < 10:
        raise ValueError(f"数据量不足以训练模型（需要至少 {window_size + 10} 个数据点，当前 {n} 个）。")

    X, y_target = create_supervised_samples(y_scaled, window_size)
    val_ratio = 0.15
    val_size = max(1, int(len(X) * val_ratio))
    X_train, X_val = X[:-val_size], X[-val_size:]
    y_train, y_val = y_target[:-val_size], y_target[-val_size:]

    config = get_model_config(len(y_train), window_size)
    batch_size = min(32, max(8, len(X_train) // 4))
    epochs = 150 if n >= 200 else 200
    lr = 1e-3
    patience = 15 if n >= 200 else 20

    results = {}

    if verbose:
        print(f"  训练 PatchTST (窗口={window_size}, 补丁={config['patch_len']}, 步长={config['stride']})...")
    try:
        model_ptst = _build_patchtst(window_size, config, device)
        model_ptst, val_loss_ptst = _train_model(
            model_ptst, X_train, y_train, X_val, y_val, device,
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
        )
        results['PatchTST'] = (model_ptst, val_loss_ptst)
        if verbose:
            print(f"  PatchTST 验证损失: {val_loss_ptst:.6f}")
    except Exception as e:
        if verbose:
            print(f"  PatchTST 训练失败: {e}")

    if verbose:
        print(f"  训练 Informer...")
    try:
        model_info = _build_informer(window_size, config, device)
        model_info, val_loss_info = _train_model(
            model_info, X_train, y_train, X_val, y_val, device,
            epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
        )
        results['Informer'] = (model_info, val_loss_info)
        if verbose:
            print(f"  Informer 验证损失: {val_loss_info:.6f}")
    except Exception as e:
        if verbose:
            print(f"  Informer 训练失败: {e}")

    if len(results) == 0:
        if verbose:
            print("  所有 Transformer 模型训练失败，使用朴素基线。")
        baseline = NaiveBaseline(strategy='drift')
        baseline.fit(y_all)
        return {
            'model': baseline,
            'model_name': 'NaiveBaseline',
            'scaler': scaler,
            'y_scaled': y_scaled,
            'window_size': window_size,
            'device': device,
            'is_baseline': True,
        }

    best_name = min(results, key=lambda k: results[k][1])
    best_model, best_val_loss = results[best_name]
    if verbose:
        print(f"  最佳模型: {best_name} (验证损失={best_val_loss:.6f})")

    return {
        'model': best_model,
        'model_name': best_name,
        'scaler': scaler,
        'y_scaled': y_scaled,
        'window_size': window_size,
        'device': device,
        'is_baseline': False,
    }


def one_step_forecast(artifact):
    model = artifact['model']
    y_scaled = artifact['y_scaled']
    window_size = artifact['window_size']
    scaler = artifact['scaler']
    device = artifact['device']
    is_baseline = artifact['is_baseline']
    model_name = artifact['model_name']

    if is_baseline:
        pred = model.predict()
        return {
            'prediction': float(pred),
            'lower': None,
            'upper': None,
            'model_name': model_name,
        }

    pred, lower, upper = _compute_confidence_interval(
        model, y_scaled, window_size, scaler, device, n_mc=30
    )

    return {
        'prediction': float(pred),
        'lower': float(lower),
        'upper': float(upper),
        'model_name': model_name,
    }


def rolling_backtest(y_all, dates, device='cpu', verbose=True):
    n = len(y_all)
    window_size = compute_window_size(n)

    split_idx = int(n * 0.8)
    y_test = y_all[split_idx:]
    y_train_init = y_all[:split_idx]
    dates_test = dates[split_idx:] if dates is not None else None

    n_test = len(y_test)
    if verbose:
        print(f"  滚动回测: 训练集={split_idx}, 测试集={n_test}, 窗口={window_size}")

    predictions = []

    retrain_interval = max(1, n_test // 5) if n >= 200 else max(1, n_test // 3)
    if n < 100:
        retrain_interval = n_test + 1

    artifact = None
    for i in range(n_test):
        if i == 0 or (i % retrain_interval == 0):
            y_so_far = y_all[:split_idx + i]
            try:
                artifact = train_best_model(y_so_far, window_size, device, verbose=False)
            except Exception:
                baseline = NaiveBaseline(strategy='drift')
                baseline.fit(y_so_far)
                artifact = {
                    'model': baseline,
                    'model_name': 'NaiveBaseline',
                    'scaler': fit_scaler(y_so_far),
                    'y_scaled': transform_y(fit_scaler(y_so_far), y_so_far),
                    'window_size': window_size,
                    'device': device,
                    'is_baseline': True,
                }

        model = artifact['model']
        scaler = artifact['scaler']

        if artifact['is_baseline']:
            pred = model.predict()
        else:
            y_so_far_scaled = artifact['y_scaled']
            pred = _predict_one_step(model, y_so_far_scaled, window_size, scaler, device)

        predictions.append(float(pred))

        if not artifact['is_baseline']:
            new_val = transform_y(scaler, np.array([y_all[split_idx + i]]))
            artifact['y_scaled'] = np.append(artifact['y_scaled'], new_val[0])

        if verbose and (i + 1) % max(1, n_test // 10) == 0:
            print(f"  回测进度: {i + 1}/{n_test}")

    metrics = compute_all_metrics(y_test, predictions)

    return {
        'predictions': predictions,
        'y_test': y_test.tolist(),
        'dates_test': dates_test.tolist() if dates_test is not None else None,
        'metrics': metrics,
        'window_size': window_size,
        'train_size': split_idx,
        'test_size': n_test,
    }


def run_full_pipeline(file_path, device='cpu'):
    y, dates, has_date = validate_and_load(file_path)

    n = len(y)
    if n < 15:
        raise ValueError(f"数据量太少（{n} 个点），至少需要 15 个数据点才能进行预测。")

    window_size = compute_window_size(n)

    print(f"[1/3] 训练主模型 (PatchTST / Informer 自动选择)...")
    artifact = train_best_model(y, window_size, device, verbose=True)

    print(f"[2/3] 生成单步预测...")
    onestep = one_step_forecast(artifact)

    print(f"[3/3] 执行滚动回测...")
    bt_result = rolling_backtest(y, dates, device, verbose=True)

    return {
        'onestep': onestep,
        'backtest': bt_result,
        'n_samples': n,
        'window_size': window_size,
        'has_date': has_date,
        'dates': dates,
        'y_all': y,
    }
