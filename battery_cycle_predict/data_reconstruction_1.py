import pandas as pd
import numpy as np
from jinja2.nodes import Break
from sympy import false

# 重新读取文件
excel_file = pd.ExcelFile('data_2/B6.xlsx')
df = excel_file.parse('702535-2')
df = df[2:]
df.columns = range(df.shape[1])

# 定义时间转秒函数
def time_to_seconds(time_str):
    if pd.notnull(time_str):
        if isinstance(time_str, str):
            if ':' in time_str:
                h, m, s = map(int, time_str.split(':'))
                return h * 3600 + m * 60 + s

# 初始化存储列表
index_list = []
cycle_list = []
capacity_list = []
soh_list = []
ccct_list = []
cvct_list = []
ccdischarge_list = []

current_cycle = 0
ccct = np.nan
cvct = np.nan
ccdischarge = np.nan
capacity = np.nan
index = 0
flag=False
k=0
for i in range(len(df)):

    # 识别恒流充电时间（CCCT）
    if df.iloc[i, 2] == "恒流充电":
        n=str(df.iloc[i, 3])
        ccct = time_to_seconds(n)
        k+=1
    # 识别恒压充电时间（CVCT）
    elif df.iloc[i, 2] == "恒压充电":
        n = str(df.iloc[i, 3])
        cvct = time_to_seconds(n)
        k+=1
    # 识别恒流放电时间（CCdischarge）
    elif df.iloc[i, 2] == "恒流放电":
        n = str(df.iloc[i, 3])
        ccdischarge = time_to_seconds(n)
        k+=1
    # 识别容量（第二个搁置后向上找）
    elif df.iloc[i, 2] == "搁置":
        # 找到第二个搁置
        if flag==False:
            flag=True
            k+=1
        else:
            capacity = float(df.iloc[i-1, 6])
            flag=False
            k+=1

    initial_capacity = df.iloc[21, 6]
    soh = (capacity / initial_capacity) * 100 if pd.notnull(capacity) and pd.notnull(initial_capacity) and initial_capacity != 0 else np.nan
    if k==5:
        current_cycle+=1
        k=0
        index_list.append(index)
        cycle_list.append(current_cycle)
        capacity_list.append(capacity)
        soh_list.append(soh)
        ccct_list.append(ccct)
        cvct_list.append(cvct)
        ccdischarge_list.append(ccdischarge)
        index += 1

# 构建新 DataFrame
new_df = pd.DataFrame({
    'index': index_list,
    'cycle': cycle_list,
    'capacity': capacity_list,
    'SoH': soh_list,
    'CCCT': ccct_list,
    'CVCT': cvct_list,
    'CCdischarge': ccdischarge_list
})

# 保存为新文件
new_df.to_csv('train_data/B6_A.csv', index=False)