from flask import Flask, request, jsonify, render_template
import pandas as pd
from flask_cors import CORS
import webbrowser
from threading import Timer
from main import predict_from_test_data
import os

app = Flask(__name__)
CORS(app)  # 解决跨域问题


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 检查是否有文件上传
        if 'file' not in request.files:
            return jsonify({'error': '未上传测试文件'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '未选择测试文件'}), 400

        # 读取测试文件
        try:
            if file.filename.endswith('.csv'):
                test_df = pd.read_csv(file, index_col=0).dropna()  # 假设索引为循环次数
            elif file.filename.endswith(('.xlsx', '.xls')):
                test_df = pd.read_excel(file, index_col=0).dropna()
            else:
                return jsonify({'error': '仅支持CSV和Excel格式'}), 400

            # 检查是否包含'capacity'列
            if 'capacity' not in test_df.columns:
                return jsonify({'error': '文件必须包含"capacity"列'}), 400
        except Exception as e:
            return jsonify({'error': f'文件解析错误: {str(e)}'}), 400

        # 调用预测函数
        result = predict_from_test_data(test_df)

        Timer(1, lambda: os._exit(0)).start()

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': f'服务器错误: {str(e)}'}), 500


def open_browser():
    """启动后自动打开浏览器"""
    webbrowser.open_new('http://127.0.0.1:5000/')


if __name__ == '__main__':
    # 启动服务器时自动打开浏览器
    Timer(1, open_browser).start()
    app.run(debug=False)