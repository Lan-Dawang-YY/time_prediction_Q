import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# 设置页面配置
st.set_page_config(page_title="住院天数 (LOS) 预测系统 - Q版", layout="centered")

# 定义所有的特征列表 (模型训练时使用的全量特征)
ALL_FEATURES = [
    '性别', '年龄', '创伤意图', '创伤类型', 'EMS响应时间', 'EMS现场时间', 'EMS转运时间', 
    '院前心脏骤停', '收缩压', '脉搏', '体温', '呼吸频率', '呼吸支持', '血氧饱和度', 
    '氧气补充', 'BMI', '头颈部创伤', '面部创伤', '胸部创伤', '腹部创伤', '四肢创伤', 
    '体表创伤', 'GCS', '合并症', 'ISS', '医院教学状态', '医院类型', '医院床位', '医院级别'
]

# 定义所有特征的中位数 (用于填充未输入的特征)
FEATURE_MEDIANS = {
    '性别': 1.0, '年龄': 28.0, '创伤意图': 3.0, '创伤类型': 1.0, 'EMS响应时间': 8.0, 
    'EMS现场时间': 10.0, 'EMS转运时间': 20.0, '院前心脏骤停': 0.0, '收缩压': 122.0, 
    '脉搏': 96.0, '体温': 37.0, '呼吸频率': 20.0, '呼吸支持': 0.0, '血氧饱和度': 98.0, 
    '氧气补充': 0.0, 'BMI': 26.0, '头颈部创伤': 0.0, '面部创伤': 0.0, '胸部创伤': 0.0, 
    '腹部创伤': 0.0, '四肢创伤': 0.0, '体表创伤': 1.0, 'GCS': 15.0, '合并症': 0.0, 
    'ISS': 21.0, '医院教学状态': 0.0, '医院类型': 1.0, '医院床位': 4.0, '医院级别': 1.0
}

# 预测阈值 (75% 分位数)
THRESHOLD = 19

# 加载模型和前20个特征列表
@st.cache_resource
def load_assets():
    # 使用相对当前文件的路径
    current_dir = Path(__file__).parent
    model = joblib.load(current_dir / 'lgbm_model.pkl')
    top_20_features = joblib.load(current_dir / 'top_20_features.pkl')
    return model, top_20_features

model, top_20_features = load_assets()

# 界面标题
st.title("🏥 创伤患者住院天数 (LOS) 预测系统")
st.markdown(f"""
本系统基于 **LightGBM** 模型，通过输入的 20 个临床指标预测患者是否为 **长住院**。
- **长住院定义**: 住院天数 ≥ {THRESHOLD} 天 (基于 75% 分位数校准)
- **预测目标**: 患者住院时间是否会超过常规水平。
""")

# 定义前20个特征的描述和范围
feature_info = {
    "ISS": {"label": "ISS (损伤严重程度评分)", "min": 16, "max": 75, "default": 21, "type": "number"},
    "BMI": {"label": "BMI (身体质量指数)", "min": 10.0, "max": 60.0, "default": 26.0, "type": "number"},
    "脉搏": {"label": "脉搏 (次/分)", "min": 30, "max": 200, "default": 96, "type": "number"},
    "收缩压": {"label": "收缩压 (mmHg)", "min": 40, "max": 220, "default": 122, "type": "number"},
    "年龄": {"label": "年龄 (岁)", "min": 16, "max": 120, "default": 28, "type": "number"},
    "EMS转运时间": {"label": "EMS转运时间 (分钟)", "min": 0, "max": 1500, "default": 20, "type": "number"},
    "EMS响应时间": {"label": "EMS响应时间 (分钟)", "min": 0, "max": 1500, "default": 8, "type": "number"},
    "GCS": {"label": "GCS (格拉斯哥昏迷评分)", "min": 3, "max": 15, "default": 15, "type": "number"},
    "体温": {"label": "体温 (°C)", "min": 20.0, "max": 45.0, "default": 37.0, "type": "number"},
    "EMS现场时间": {"label": "EMS现场时间 (分钟)", "min": 0, "max": 1000, "default": 10, "type": "number"},
    "呼吸频率": {"label": "呼吸频率 (次/分)", "min": 0, "max": 100, "default": 20, "type": "number"},
    "血氧饱和度": {"label": "血氧饱和度 (%)", "min": 0, "max": 100, "default": 98, "type": "number"},
    "创伤意图": {"label": "创伤意图 (1-10)", "min": 1, "max": 10, "default": 3, "type": "number"},
    "医院床位": {"label": "医院床位等级 (1-10)", "min": 1, "max": 10, "default": 4, "type": "number"},
    "腹部创伤": {"label": "腹部创伤 (0:无, 1:有)", "options": [0, 1], "default": 0, "type": "radio"},
    "氧气补充": {"label": "氧气补充 (0:无, 1:有)", "options": [0, 1], "default": 0, "type": "radio"},
    "头颈部创伤": {"label": "头颈部创伤 (0:无, 1:有)", "options": [0, 1], "default": 0, "type": "radio"},
    "四肢创伤": {"label": "四肢创伤 (0:无, 1:有)", "options": [0, 1], "default": 0, "type": "radio"},
    "合并症": {"label": "合并症 (0:无, 1:有)", "options": [0, 1], "default": 0, "type": "radio"},
    "体表创伤": {"label": "体表创伤 (0:无, 1:有)", "options": [0, 1], "default": 1, "type": "radio"},
}

# 界面布局
st.header("📋 请填写患者临床指标")
col1, col2 = st.columns(2)
user_inputs = {}

for i, feat in enumerate(top_20_features):
    info = feature_info.get(feat, {"label": feat, "min": 0, "max": 1000, "default": 0, "type": "number"})
    with col1 if i % 2 == 0 else col2:
        if info["type"] == "number":
            if isinstance(info["default"], int):
                user_inputs[feat] = st.number_input(info["label"], min_value=int(info["min"]), max_value=int(info["max"]), value=int(info["default"]))
            else:
                user_inputs[feat] = st.number_input(info["label"], min_value=float(info["min"]), max_value=float(info["max"]), value=float(info["default"]), format="%.1f")
        elif info["type"] == "radio":
            user_inputs[feat] = st.radio(info["label"], info["options"], index=info["options"].index(info["default"]), horizontal=True)

# 预测按钮
st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 开始预测", use_container_width=True, type="primary"):
    # 1. 构建完整的特征输入 (初始值为中位数)
    full_input = FEATURE_MEDIANS.copy()
    
    # 2. 用用户输入更新对应的特征
    for feat, val in user_inputs.items():
        full_input[feat] = val
    
    # 3. 转换为 DataFrame 并确保特征顺序与模型一致
    input_df = pd.DataFrame([full_input])[ALL_FEATURES]
    
    # 4. 获取概率和分类
    prob = model.predict_proba(input_df)[0][1]
    prediction = "长住院 (Long Stay)" if prob >= 0.5 else "短住院 (Short Stay)"
    
    # 显示结果
    st.divider()
    st.subheader("预测结果")
    
    if prob >= 0.5:
        st.error(f"预测结果为: **{prediction}**")
        st.write(f"该患者长住院 (≥{THRESHOLD}天) 的概率为: **{prob:.2%}**")
    else:
        st.success(f"预测结果为: **{prediction}**")
        st.write(f"该患者长住院 (≥{THRESHOLD}天) 的概率为: **{prob:.2%}**")
    
    st.progress(float(prob))

st.divider()
st.sidebar.info(f"注：模型已基于 {THRESHOLD} 天阈值校准。")
st.info("注：本系统仅供学术研究参考，不作为临床诊断的唯一依据。")
