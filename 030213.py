import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# ===============================
# 1️⃣ 页面设置
# ===============================
st.set_page_config(page_title="VTE Risk Prediction", layout="wide")

st.title("ICU VTE Risk Prediction & SHAP Explanation")
st.write("基于 LightGBM 的静脉血栓栓塞 (VTE) 风险预测")

# ===============================
# 2️⃣ 加载模型
# ===============================
@st.cache_resource
def load_model():
    pipeline = joblib.load("best_LGB_model.pkl")
    return pipeline

pipeline = load_model()
scaler = pipeline.named_steps["scaler"]
lgb_model = pipeline.named_steps["classifier"]
st.success("✅ 模型加载成功")

# ===============================
# 3️⃣ 输入特征
# ===============================
st.sidebar.header("输入患者特征")

def user_input_features():
    data = {
        "vte_history": st.sidebar.selectbox("VTE历史", [0,1]),
        "cancer": st.sidebar.selectbox("癌症", [0,1]),
        "respiratory_failure": st.sidebar.selectbox("呼吸衰竭", [0,1]),
        "heart_failure": st.sidebar.selectbox("心力衰竭", [0,1]),
        "albumin_max": st.sidebar.number_input("最大白蛋白(g/dL)", 0.0, 10.0, 3.5),
        "creatinine_max": st.sidebar.number_input("最大肌酐(mg/dL)", 0.0, 20.0, 1.0),
        "inr_min": st.sidebar.number_input("最小INR", 0.5, 5.0, 1.0),
        "pt_min": st.sidebar.number_input("最小PT", 5.0, 30.0, 12.0),
        "alt_max": st.sidebar.number_input("最大ALT(U/L)", 0.0, 1000.0, 35.0),
        "fresh_frozen_plasma_input": st.sidebar.number_input("FFP输入量(ml)", 0, 5000, 0),
        "platelets_input": st.sidebar.number_input("血小板输入量(ml)", 0, 1000, 0),
        "rbw_input": st.sidebar.number_input("红细胞输入量(ml)", 0, 5000, 0),
        "vasopressin": st.sidebar.selectbox("血管加压药", [0,1]),
        "sedative": st.sidebar.selectbox("镇静剂", [0,1]),
        "cvc": st.sidebar.selectbox("中心静脉导管", [0,1])
    }
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

# ===============================
# 4️⃣ 数据标准化
# ===============================
X_scaled = scaler.transform(input_df)
X_scaled = pd.DataFrame(X_scaled, columns=input_df.columns)

# ===============================
# 5️⃣ 预测
# ===============================
pred_prob = lgb_model.predict_proba(X_scaled)[:,1][0]
st.subheader("预测结果")
st.write(f"该患者发生VTE的风险概率: **{pred_prob:.2%}**")

# ===============================
# 6️⃣ SHAP 可解释性
# ===============================
st.subheader("SHAP特征贡献解释")
explainer = shap.TreeExplainer(lgb_model)
shap_values = explainer(X_scaled)

# 绘制 SHAP 图
fig, ax = plt.subplots()
shap.summary_plot(shap_values.values, X_scaled, show=False)
st.pyplot(fig)