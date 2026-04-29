import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forecast import run_full_pipeline

st.set_page_config(
    page_title="时间序列预测系统",
    page_icon="📈",
    layout="wide",
)

try:
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC', 'DejaVu Sans', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    fig_test = plt.figure()
    fig_test.text(0.5, 0.5, '测试')
    plt.close(fig_test)
except Exception:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

st.markdown("""
<style>
    .main-header { font-size: 2rem; font-weight: 700; color: #1f77b4; }
    .metric-card { background: #f0f2f6; border-radius: 10px; padding: 15px; text-align: center; }
    .metric-value { font-size: 1.5rem; font-weight: 700; color: #1f77b4; }
    .metric-label { font-size: 0.85rem; color: #666; }
    .prediction-box { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                      border-radius: 15px; padding: 25px; color: white; text-align: center; }
    .prediction-value { font-size: 2.5rem; font-weight: 700; }
    .prediction-label { font-size: 0.9rem; opacity: 0.9; }
    .success-box { background: #d4edda; border: 1px solid #c3e6cb; border-radius: 8px;
                   padding: 12px; margin: 10px 0; }
    .error-box { background: #f8d7da; border: 1px solid #f5c6cb; border-radius: 8px;
                 padding: 12px; margin: 10px 0; }
</style>
""", unsafe_allow_html=True)


def generate_excel(bt_result, has_date, dates_test):
    rows = []
    for i in range(len(bt_result['predictions'])):
        row = {}
        if has_date and dates_test is not None:
            row['date'] = dates_test[i]
        row['y'] = round(bt_result['predictions'][i], 6)
        rows.append(row)
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Predictions')
        metrics_df = pd.DataFrame([bt_result['metrics']])
        metrics_df.to_excel(writer, index=False, sheet_name='Metrics')
    buf.seek(0)
    return buf


def plot_backtest(bt_result, has_date, dates_test, y_all, split_idx):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    y_true = bt_result['y_test']
    y_pred = bt_result['predictions']

    x_axis = list(range(len(y_true)))
    if has_date and dates_test is not None:
        try:
            x_labels = [str(d)[:10] for d in dates_test]
        except Exception:
            x_labels = x_axis
    else:
        x_labels = x_axis

    ax1 = axes[0]
    ax1.plot(x_axis, y_true, 'b-o', markersize=3, label='Actual', linewidth=1.5)
    ax1.plot(x_axis, y_pred, 'r--s', markersize=3, label='Predicted', linewidth=1.5)
    ax1.fill_between(x_axis, y_true, y_pred, alpha=0.15, color='orange')
    ax1.set_title('Rolling Backtest: Actual vs Predicted', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Test Period Index')
    ax1.set_ylabel('y')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    step = max(1, len(x_axis) // 10)
    tick_positions = x_axis[::step]
    tick_labels = [x_labels[i] if i < len(x_labels) else '' for i in tick_positions]
    ax1.set_xticks(tick_positions)
    ax1.set_xticklabels(tick_labels, rotation=30, fontsize=8)

    ax2 = axes[1]
    errors = [t - p for t, p in zip(y_true, y_pred)]
    ax2.bar(x_axis, errors, color=['green' if e >= 0 else 'red' for e in errors], alpha=0.6)
    ax2.axhline(y=0, color='black', linewidth=0.8)
    ax2.set_title('Prediction Error (Actual - Predicted)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Test Period Index')
    ax2.set_ylabel('Error')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(tick_positions)
    ax2.set_xticklabels(tick_labels, rotation=30, fontsize=8)

    plt.tight_layout()
    return fig


def plot_full_series(y_all, dates, onestep_pred, has_date, split_idx=None):
    fig, ax = plt.subplots(figsize=(14, 5))

    if has_date and dates is not None:
        try:
            x_axis = list(range(len(y_all)))
            x_labels = [str(d)[:10] for d in dates]
        except Exception:
            x_axis = list(range(len(y_all)))
            x_labels = x_axis
    else:
        x_axis = list(range(len(y_all)))
        x_labels = x_axis

    ax.plot(x_axis, y_all, 'b-', linewidth=1.2, label='Historical Data')

    if split_idx is not None:
        ax.axvline(x=split_idx, color='gray', linestyle='--', linewidth=1, alpha=0.7, label='Train/Test Split')

    next_idx = len(y_all)
    ax.scatter([next_idx], [onestep_pred], color='red', s=120, zorder=5, marker='*', label=f'Next-step Forecast: {onestep_pred:.4f}')

    ax.set_title('Time Series Overview + One-step Forecast', fontsize=14, fontweight='bold')
    ax.set_xlabel('Time Index')
    ax.set_ylabel('y')
    ax.legend()
    ax.grid(True, alpha=0.3)

    step = max(1, len(x_axis) // 15)
    tick_positions = x_axis[::step] + [next_idx]
    tick_labels = [x_labels[i] if i < len(x_labels) else '' for i in x_axis[::step]] + ['N+1']
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels, rotation=30, fontsize=7)

    plt.tight_layout()
    return fig


st.markdown('<div class="main-header">📈 Time Series Transformer Forecasting</div>', unsafe_allow_html=True)
st.markdown("**Upload Excel → Auto One-step Forecast + Rolling Backtest → Download Results**")
st.markdown("---")

with st.expander("📋 Data Format Requirements", expanded=False):
    st.markdown("""
    - File type: `.xlsx`
    - Reads the first sheet
    - **Required**: column `y` (numeric, no missing values)
    - **Optional**: column `date` (display only, not used in modeling)
    - Data sorted from oldest to newest
    """)

uploaded_file = st.file_uploader("📤 Upload Excel Time Series File", type=['xlsx'], key='uploader')

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.xlsx') as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    try:
        with st.spinner("Validating data..."):
            from data_utils import validate_and_load
            y, dates, has_date = validate_and_load(tmp_path)

        st.success(f"✅ Data loaded successfully! {len(y)} records found.")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Data Points", f"{len(y)}")
        with col2:
            st.metric("Mean of y", f"{np.mean(y):.4f}")
        with col3:
            st.metric("Std of y", f"{np.std(y):.4f}")

        with st.expander("📊 Data Preview", expanded=True):
            preview_n = min(20, len(y))
            preview_data = {'index': list(range(preview_n)), 'y': y[:preview_n]}
            if has_date:
                preview_data['date'] = dates[:preview_n]
            st.dataframe(pd.DataFrame(preview_data), use_container_width=True)

        if st.button("🚀 Start Forecasting", type="primary", use_container_width=True):
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

            progress_text = st.empty()
            progress_bar = st.progress(0)

            progress_text.text("🔧 [1/3] Training Transformer model (PatchTST / Informer)...")
            progress_bar.progress(10)

            result = run_full_pipeline(tmp_path, device=device)

            progress_text.text("✅ [2/3] One-step forecast complete!")
            progress_bar.progress(70)

            progress_text.text("✅ [3/3] Rolling backtest complete!")
            progress_bar.progress(100)

            st.session_state['result'] = result
            st.session_state['tmp_path'] = tmp_path

            progress_text.empty()
            progress_bar.empty()

    except ValueError as e:
        st.error(f"❌ Data validation failed: {e}")
    except Exception as e:
        st.error(f"❌ Processing failed: {e}")

if 'result' in st.session_state:
    result = st.session_state['result']
    onestep = result['onestep']
    bt = result['backtest']

    st.markdown("---")
    st.markdown("## 🔮 One-step Forecast Result")

    pred_col1, pred_col2, pred_col3 = st.columns([2, 1, 1])
    with pred_col1:
        ci_text = ""
        if onestep.get('lower') is not None and onestep.get('upper') is not None:
            ci_text = f"<br><span class='prediction-label'>95% CI: [{onestep['lower']:.4f}, {onestep['upper']:.4f}]</span>"
        st.markdown(f"""
        <div class="prediction-box">
            <div class="prediction-label">Next-step forecast y_{{N+1}}</div>
            <div class="prediction-value">{onestep['prediction']:.4f}</div>
            {ci_text}
            <br><span class='prediction-label'>Model: {onestep['model_name']}</span>
        </div>
        """, unsafe_allow_html=True)

    with pred_col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Model Used</div>
            <div class="metric-value" style="font-size:1.1rem">{onestep['model_name']}</div>
        </div>
        """, unsafe_allow_html=True)
    with pred_col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Data Points</div>
            <div class="metric-value">{result['n_samples']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📊 Rolling Backtest Results")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">RMSE</div>
            <div class="metric-value">{bt['metrics']['RMSE']:.4f}</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">MAE</div>
            <div class="metric-value">{bt['metrics']['MAE']:.4f}</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">MAPE (%)</div>
            <div class="metric-value">{bt['metrics']['MAPE']:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    info_col1, info_col2, info_col3 = st.columns(3)
    with info_col1:
        st.info(f"Train size: {bt['train_size']}")
    with info_col2:
        st.info(f"Test size: {bt['test_size']}")
    with info_col3:
        st.info(f"Window size: {bt['window_size']}")

    st.markdown("### 📈 Full Series + One-step Forecast")
    fig_full = plot_full_series(
        result['y_all'], result['dates'], onestep['prediction'],
        result['has_date'], bt['train_size']
    )
    st.pyplot(fig_full)
    plt.close(fig_full)

    st.markdown("### 📈 Backtest Comparison")
    fig_bt = plot_backtest(
        bt, result['has_date'], bt.get('dates_test'),
        result['y_all'], bt['train_size']
    )
    st.pyplot(fig_bt)
    plt.close(fig_bt)

    with st.expander("📋 Backtest Detail Data", expanded=False):
        detail_rows = []
        for i in range(len(bt['predictions'])):
            row = {'Index': i + 1}
            if result['has_date'] and bt.get('dates_test') is not None:
                row['date'] = bt['dates_test'][i]
            row['Actual'] = round(bt['y_test'][i], 6)
            row['Predicted'] = round(bt['predictions'][i], 6)
            row['Error'] = round(bt['y_test'][i] - bt['predictions'][i], 6)
            detail_rows.append(row)
        st.dataframe(pd.DataFrame(detail_rows), use_container_width=True)

    st.markdown("---")
    st.markdown("## 📥 Download Prediction Results")

    excel_buf = generate_excel(bt, result['has_date'], bt.get('dates_test'))
    st.download_button(
        label="⬇️ Download Prediction Excel",
        data=excel_buf,
        file_name="prediction_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    st.markdown("---")
    with st.expander("ℹ️ Technical Details", expanded=False):
        st.markdown(f"""
        ### Technical Approach

        **Primary Model**: PatchTST (Patch Time Series Transformer)
        - Segments time series into fixed-length patches, mapped via linear projection to Patch Embeddings
        - Positional encoding + Transformer Encoder for global dependency
        - Patch mechanism reduces computational complexity while preserving local semantics

        **Backup Model**: Informer (ProbSparse Self-Attention)
        - ProbSparse self-attention reduces complexity from O(L²) to O(L log L)
        - Suitable for long sequence prediction; used as automatic backup

        **Fallback**: Naive Drift
        - Used when data is extremely limited or Transformer training fails

        **Current Selection**: {onestep['model_name']}

        ### Core Design
        - **Sliding window supervised learning**: Use past `window_size` points to predict next step
        - **Standardization fitted on training set only**: Strict prevention of data leakage
        - **Walk-forward backtesting**: Each test point uses only data before it
        - **MC Dropout confidence interval**: Multiple forward passes to estimate prediction uncertainty

        ### No Data Leakage Guarantee
        - StandardScaler fitted only on training segment
        - Each backtest step uses only historical data
        - No future statistics used; lag features only from historical values
        - Rolling mean/std computed only within known windows
        """)
