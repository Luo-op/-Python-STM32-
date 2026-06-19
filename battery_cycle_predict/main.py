import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm
import os
import joblib

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

model = None
feature_cols = None  # 动态特征列
t_width = 50  # 滑动窗口大小
TRAIN_FOLDER = 'train_data'
MODEL_PATH = 'battery_model.pkl'
FEATURES_METADATA = 'features_metadata.pkl'
FUTURE_STEPS = 120  # 未来预测次数（改为120）
HISTORY_TREND_WINDOW = 15  # 计算趋势的历史窗口


def get_available_features(df):
    """获取可用特征（必选+可选）"""
    mandatory_col = ['capacity']  # 核心必选特征
    optional_cols = ['residence', 'CCCT', 'CVCT', 'CCdischarge']  # 可选特征
    if not set(mandatory_col).issubset(df.columns):
        missing = set(mandatory_col) - set(df.columns)
        raise ValueError(f"缺少必选特征: {missing}（必须包含capacity）")
    available_optional = [col for col in optional_cols if col in df.columns]
    return mandatory_col + available_optional


def load_train_data():
    """加载训练数据并确定共同特征"""
    train_dfs = []
    all_available_features = []

    if not os.path.exists(TRAIN_FOLDER):
        raise FileNotFoundError(f"训练文件夹 '{TRAIN_FOLDER}' 不存在")

    for file in os.listdir(TRAIN_FOLDER):
        if file.lower().endswith('.csv'):
            file_path = os.path.join(TRAIN_FOLDER, file)
            if os.path.isfile(file_path):
                try:
                    df = pd.read_csv(file_path, index_col=0).dropna()
                    features = get_available_features(df)
                    all_available_features.append(set(features))
                    train_dfs.append(df[features])
                    print(f"加载文件: {file}，特征: {features}")
                except Exception as e:
                    print(f"处理文件 {file} 出错: {str(e)}")

    if not train_dfs:
        raise ValueError("未找到有效训练文件")

    global feature_cols
    feature_cols = list(set.intersection(*all_available_features))
    feature_cols.sort()
    print(f"共同特征: {feature_cols}")

    return [df[feature_cols] for df in train_dfs]


def convert_data(dataset, t_width):
    """转换时序数据为模型输入"""
    X, y = [], []
    for df in dataset:
        features = np.array(df[feature_cols])
        for i in range(len(features) - t_width):
            X.append(features[i:i + t_width].flatten())
            y.append(features[i + t_width, 0])  # 预测下一个capacity
    return np.array(X), np.array(y)


def train_model():
    """训练模型"""
    global model, feature_cols
    train_dfs = load_train_data()
    X_train, y_train = convert_data(train_dfs, t_width)

    n_features = len(feature_cols)
    model = RandomForestRegressor(
        n_estimators=80 + 20 * n_features,
        max_depth=20 + 5 * n_features,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_cols, FEATURES_METADATA)
    print(f"模型保存至 {MODEL_PATH}")
    return model


def load_model():
    """加载模型"""
    global model, feature_cols
    if os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_METADATA):
        model = joblib.load(MODEL_PATH)
        feature_cols = joblib.load(FEATURES_METADATA)
        print(f"加载模型，特征: {feature_cols}")
        return model
    else:
        print("重新训练模型...")
        return train_model()


def predict_from_test_data(test_df):
    """预测测试数据"""
    global model, feature_cols
    if model is None:
        model = load_model()

    # 处理测试数据特征
    test_features = []
    missing_cols = []
    for col in feature_cols:
        if col in test_df.columns:
            test_features.append(test_df[col].values)
        else:
            fill_value = test_df[feature_cols[0]].mean() if not test_df.empty else 0
            test_features.append(np.full(len(test_df), fill_value))
            missing_cols.append(col)

    if missing_cols:
        print(f"测试数据缺少特征: {missing_cols}，已填充均值")

    test_df_processed = pd.DataFrame(
        np.column_stack(test_features),
        columns=feature_cols
    )

    X_test, y_test = convert_data([test_df_processed], t_width)
    if len(X_test) == 0:
        raise ValueError("测试数据量不足（需大于50行）")

    return generate_predictions_and_charts(X_test, y_test, test_df)


def generate_predictions_and_charts(X_test, y_test, test_df):
    """生成预测结果（优化：以第10个数据为健康度基准）"""
    # 测试集预测（截取部分范围）
    start_idx, end_idx = 300, 800
    if end_idx > len(X_test):
        end_idx = len(X_test)
        start_idx = max(0, end_idx - 500)

    start_idx = min(start_idx, len(X_test) - 1)
    end_idx = min(end_idx, len(X_test))
    if start_idx >= end_idx:
        start_idx = 0
        end_idx = min(500, len(X_test))  # 最少取前500个（或全部）

    X_test_slice = X_test[start_idx:end_idx]
    y_test_slice = y_test[start_idx:end_idx]
    y_pred_test = model.predict(X_test_slice)

    # 未来120次预测
    initial_window = X_test[-1]
    future_pred = []
    n_features = len(feature_cols)
    window_reshaped = initial_window.reshape(t_width, n_features)

    # 计算初始特征趋势
    history_data = window_reshaped[-HISTORY_TREND_WINDOW:]
    x = np.arange(HISTORY_TREND_WINDOW)
    feature_trends = np.array([np.polyfit(x, history_data[:, i], 1)[0] for i in range(n_features)])
    # 特征合理范围约束
    feature_ranges = {
        i: (np.min(history_data[:, i]) * 0.85, np.max(history_data[:, i]) * 1.15)
        for i in range(n_features)
    }

    for step in tqdm(range(FUTURE_STEPS), ascii=True, desc="未来120次预测中"):
        # 每30步重新计算一次趋势
        if step % 30 == 0 and step != 0:
            recent_history = window_reshaped[-HISTORY_TREND_WINDOW:]
            feature_trends = np.array([np.polyfit(x, recent_history[:, i], 1)[0] for i in range(n_features)])

        # 预测当前容量
        pred = model.predict(initial_window.reshape(1, -1))[0]
        future_pred.append(pred)

        # 滚动窗口更新
        new_window = np.vstack([window_reshaped[1:], window_reshaped[-1].copy()])

        # 更新容量（必选特征）
        new_window[-1, 0] = pred

        # 其他特征按动态趋势+噪声更新
        for i in range(1, n_features):
            # 基础趋势
            trend = feature_trends[i]
            # 噪声幅度调整（随预测步数衰减）
            noise_scale = max(0.03, 0.1 - step / FUTURE_STEPS * 0.07)
            feature_std = np.std(history_data[:, i]) if HISTORY_TREND_WINDOW > 1 else 0.01
            noise = np.random.normal(0, feature_std * noise_scale)

            # 更新特征值并限制范围
            new_value = new_window[-2, i] + trend + noise
            min_val, max_val = feature_ranges[i]
            new_window[-1, i] = np.clip(new_value, min_val, max_val)

        # 更新窗口变量
        window_reshaped = new_window
        initial_window = new_window.flatten()

    # 健康度计算
    if len(test_df) >= 10:
        base_capacity = test_df['capacity'].iloc[9]  # 第10个数据（0索引）
    else:
        base_capacity = test_df['capacity'].iloc[-1]  # 数据不足时用最后一个数据
        print(f"警告：测试数据不足10条（共{len(test_df)}条），使用最后一条数据作为基准")

    initial_capacity = np.mean(y_test[:5])
    #print(initial_capacity)
    last_capacity = y_test[-1] if len(y_test) > 0 else 0
    #print(last_capacity)
    health_percent = round(max(0, min(100, (last_capacity / initial_capacity) * 100)), 2)
    future_capacity = future_pred[-1] if future_pred else 0
    #print(future_capacity)
    future_health_percent = round(max(0, min(100, (future_capacity / initial_capacity) * 100)), 2)

    # 评估指标（保持原逻辑）
    metrics = {
        'mse': round(mean_squared_error(y_test_slice, y_pred_test), 6),

        'r2': round(r2_score(y_test_slice, y_pred_test), 6),
        'current_health': health_percent,
        'future_120_health': future_health_percent,
        'used_features': feature_cols
    }

    # 生成图表
    charts = [
        plot_test_prediction(y_test_slice, y_pred_test, start_idx, end_idx),
        plot_future_prediction(y_test, future_pred)
    ]

    return {'metrics': metrics, 'charts': charts}

def plot_test_prediction(y_true, y_pred, start_idx, end_idx):
    plt.figure(figsize=(12, 4), dpi=150)
    x_range = np.arange(start_idx + t_width, end_idx + t_width)
    plt.plot(x_range, y_pred, label='预测值', alpha=0.8)
    plt.plot(x_range, y_true, label='真实值', alpha=0.8)
    plt.xlabel('循环次数')
    plt.ylabel('电池容量')
    plt.title('测试集容量预测对比')
    plt.legend()
    return plt_to_base64()


def plot_future_prediction(y_test, future_pred):
    plt.figure(figsize=(12, 5), dpi=150)
    # 近期真实值（显示100个作为参考）
    recent_start = max(0, len(y_test) - 100)
    recent_true = y_test[recent_start:]
    recent_x = np.arange(recent_start + t_width, len(y_test) + t_width)
    # 未来预测值
    future_x = np.arange(len(y_test) + t_width, len(y_test) + t_width + FUTURE_STEPS)

    plt.plot(recent_x, recent_true, 'o-', ms=3, lw=1.5, label='近期真实值')
    plt.plot(future_x, future_pred, 'r-', lw=1.5, label=f'未来{FUTURE_STEPS}次预测值')
    plt.xlabel('循环次数')
    plt.ylabel('电池容量')
    plt.title(f'未来{FUTURE_STEPS}次循环容量预测')
    plt.legend()
    plt.grid(alpha=0.3)
    return plt_to_base64()


def plt_to_base64():
    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# 初始化模型
try:
    model = load_model()
    print("模型准备完成，等待测试数据上传...")
except Exception as e:
    print(f"模型初始化失败: {str(e)}")