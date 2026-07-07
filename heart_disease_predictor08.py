import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import shap
from PIL import Image
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# -------------------------- 全局CSS（重点修复表格字体+居中+按钮样式） --------------------------
st.markdown("""
<style>
    /* 页面整体淡蓝色背景 */
    .stApp {
        background-color: #f0f8ff;
    }
    .block-container { 
        padding-top: 2rem; 
        padding-bottom: 2rem; 
    }
    /* 全局所有文字统一 Times New Roman */
    * {
        font-family: 'Times New Roman', serif !important;
    }
    /* 一级大标题居中、加粗 */
    h1 { 
        font-size: 2.2rem !important; 
        text-align: center !important;
        font-weight: bold !important;
    }
    /* 二级子标题居中加粗 */
    h3 { 
        font-size: 1.5rem !important;
        text-align: center !important;
        font-weight: bold !important;
    }

    /* ========== 强制图片与图注绝对居中 ========== */
    div[data-testid="stImage"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        width: 100% !important;
        margin: 0 auto !important;
        text-align: center !important;
    }
    div[data-testid="stImage"] img {
        margin: 0 auto !important;
    }
    div[data-testid="caption"] {
        text-align: center !important;
        font-size: 1.1rem !important;
        margin-top: 8px !important;
    }

    /* ========== 中栏输入框字体全面放大 ========== */
    div[data-testid="stNumberInput"] label p {
        font-size: 1.25rem !important; 
        font-weight: bold !important;
        color: #2c3e50 !important;
    }
    div[data-testid="stNumberInput"] input {
        font-size: 1.2rem !important; 
        height: 2.8rem !important; 
    }

    /* ========== 表格专属修复：字体生效 + 全居中 ========== */
    [data-testid="stDataFrame"] table {
        font-family: 'Times New Roman', serif !important;
        width: 100%;
    }
    [data-testid="stDataFrame"] th {
        font-family: 'Times New Roman', serif !important;
        text-align: center !important;
        vertical-align: middle !important;
        font-weight: bold !important;
    }
    [data-testid="stDataFrame"] td {
        font-family: 'Times New Roman', serif !important;
        text-align: center !important;
        vertical-align: middle !important;
    }

    /* ========== 预测按钮专属修复：加粗、变红、放大 ========== */
    .stButton > button[kind="primary"] {
        font-family: 'Times New Roman', serif !important;
        background-color: #FFFFFF !important; 
        border: 2px solid red !important; 
        border-radius: 8px !important;
        height: 5.5rem !important; 
    }
    .stButton > button[kind="primary"] * {
        color: red !important; 
        font-weight: bold !important;
        font-size: 2rem !important; 
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #e6e6e6 !important; 
        border-color: #000000 !important;
    }
    .stButton > button[kind="primary"]:hover * {
        color: #000000 !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------- 14个特征配置 --------------------------
feature_display = {
    'charlson_comorbidity_index': 'Charlson Index',
    'sapsii_score': 'SAPS II',
    'lods_score': 'LODS Score',
    'icu_stay_hours': 'ICU Stay Length',
    'heart_rate': 'Heart Rate',
    'resp_rate': 'Respiratory Rate',
    'has_metastasis': 'Metastasis Status',
    'platelet': 'Platelet Count',
    'bicarbonate': 'Bicarbonate',
    'lactate': 'Lactate',
    'potassium': 'Potassium',
    'sodium': 'Sodium',
    'rdw': 'RDW',
    'bun': 'BUN'
}
feature_list = list(feature_display.keys())
feature_units = [
    "score", "score", "score", "hours", "bpm", "bpm", "0=No, 1=Yes",
    "x10⁹/L", "mmol/L", "mmol/L", "mmol/L", "mmol/L", "%", "mmol/L"
]


# -------------------------- LGBM 模型与SHAP解释器加载（全局缓存） --------------------------
@st.cache_resource
def load_model_and_explainer():
    # 变更为加载 LightGBM 模型
    model = joblib.load('lgb_model.pkl')
    explainer = shap.TreeExplainer(model)
    return model, explainer


try:
    model, explainer = load_model_and_explainer()
except Exception as e:
    st.error(f"Model loading failed: {e}\nPlease ensure lgb_model.pkl is in the current directory.")
    st.stop()

# -------------------------- 页面基础配置 --------------------------
st.set_page_config(page_title="ICU Mortality Predictor", layout="wide")

# 更新主标题：明确为死亡风险预测
st.title("ICU Mortality Risk Predictor for Colorectal Cancer (CRC) Patients")
st.markdown("---")

# -------------------------- 三栏主布局 --------------------------
col_left, col_mid, col_right = st.columns([0.8, 1, 1.2])

# ========== 左栏 - 系统介绍 + 本地图片 ==========
# ========== 左栏 - 系统介绍 + 本地图片 ==========
with col_left:
    st.subheader("System Introduction")
    st.markdown("""
    <p style="font-family: 'Times New Roman', serif; font-size: 1.3rem; line-height: 1.8; text-align: justify; margin: 0;">
     &nbsp;&nbsp;&nbsp;&nbsp;This intelligent risk prediction system is a professional clinical decision support tool specifically developed for colon cancer patients admitted to the Intensive Care Unit (ICU). Colorectal Cancer (CRC) patients in the ICU often face highly complex clinical courses due to extensive surgical trauma, severe infections, or multi-organ dysfunction. By utilizing the advanced LightGBM machine learning algorithm, this system accurately predicts the ultimate clinical endpoint: <strong>Survival (0) vs. Mortality (1)</strong>. Early and individualized mortality risk stratification is paramount for guiding aggressive clinical interventions, optimizing resource allocation, and ultimately improving patient survival rates.
    </p>

    <p style="font-family: 'Times New Roman', serif; font-size: 1.35rem; font-weight: bold; margin: 18px 0 8px 0;">Core Technical Features:</p>
    <ul style="font-family: 'Times New Roman', serif; font-size: 1.3rem; line-height: 1.8; padding-left: 20px; margin: 0;">
    <li><strong>Tailored for Colorectal Oncology:</strong> Designed specifically around the critical care physiological trajectories of colon cancer patients;</li>
    <li><strong>Mortality Endpoint Focus:</strong> Directly predicts the probability of ICU mortality, providing unequivocal guidance for life-saving decision-making;</li>
    <li><strong>14 Multidimensional Predictors:</strong> Incorporates 14 core clinical indicators spanning tumor status, vital signs, organ function (e.g., BUN), and critical illness scores (SAPS II, LODS);</li>
    <li><strong>Explainable AI via SHAP:</strong> Visually unpacks the "black box" of the model, explicitly showing how each physiological parameter drives the patient toward survival or mortality.</li>
    </ul>
    """, unsafe_allow_html=True)

    try:
        local_img = Image.open("1.png")
        st.image(local_img, caption="Clinical Decision Support System", width=600)
    except FileNotFoundError:
        st.info("Local image missing, replace '1.png' path with your own picture.")

# ========== 中栏 - 14个参数动态输入 + 预测按钮 ==========
with col_mid:
    st.subheader("Parameter Input")
    input_dict = {}

    # 按照您给定的 14 个特征依次构建输入框，并给定合理的临床默认值与跨度
    input_dict["charlson_comorbidity_index"] = st.number_input(
        "Charlson Comorbidity Index", min_value=0, max_value=30, value=2
    )
    input_dict["sapsii_score"] = st.number_input(
        "SAPS II Score", min_value=0, max_value=163, value=30
    )
    input_dict["lods_score"] = st.number_input(
        "LODS Score", min_value=0, max_value=22, value=5
    )
    input_dict["icu_stay_hours"] = st.number_input(
        "ICU Stay Length (hours)", min_value=0.0, max_value=2000.0, value=48.0, step=1.0
    )
    input_dict["heart_rate"] = st.number_input(
        "Heart Rate (bpm)", min_value=0.0, max_value=250.0, value=80.0, step=1.0
    )
    input_dict["resp_rate"] = st.number_input(
        "Respiratory Rate (bpm)", min_value=0.0, max_value=70.0, value=20.0, step=1.0
    )
    input_dict["has_metastasis"] = st.number_input(
        "Has Metastasis (0=No, 1=Yes)", min_value=0, max_value=1, value=0
    )
    input_dict["platelet"] = st.number_input(
        "Platelet Count (x10⁹/L)", min_value=0.0, max_value=1000.0, value=200.0, step=5.0
    )
    input_dict["bicarbonate"] = st.number_input(
        "Bicarbonate (mmol/L)", min_value=0.0, max_value=50.0, value=24.0, step=0.5
    )
    input_dict["lactate"] = st.number_input(
        "Lactate (mmol/L)", min_value=0.0, max_value=30.0, value=1.5, step=0.1
    )
    input_dict["potassium"] = st.number_input(
        "Potassium (mmol/L)", min_value=0.0, max_value=10.0, value=4.0, step=0.1
    )
    input_dict["sodium"] = st.number_input(
        "Sodium (mmol/L)", min_value=100.0, max_value=180.0, value=140.0, step=1.0
    )
    input_dict["rdw"] = st.number_input(
        "RDW (%)", min_value=0.0, max_value=50.0, value=13.5, step=0.1
    )
    input_dict["bun"] = st.number_input(
        "BUN (mmol/L)", min_value=0.0, max_value=100.0, value=7.0, step=0.5
    )

    st.markdown("---")
    predict_btn = st.button("Make Risk Prediction", type="primary", use_container_width=True)

# ========== 右栏 - 输入预览表格及结果 ==========
with col_right:
    st.subheader("Input Preview & Result")

    # 1. 构造包含 14 个指标的数据表
    display_df = pd.DataFrame({
        "Indicator": [feature_display[feat] for feat in feature_list],
        "Value": [input_dict[feat] for feat in feature_list],
        "Unit": feature_units
    })

    # 2. 用 Pandas Style 转换为大字体全居中 HTML 表格
    html_table = (
        display_df.style
        .format({'Value': '{:.2f}'})
        .set_properties(**{
            'text-align': 'center',
            'font-family': "'Times New Roman', serif",
            'font-size': '18px',
            'border': '1px solid #e0e0e0'
        })
        .set_table_styles([
            {
                'selector': 'th',
                'props': [
                    ('text-align', 'center'),
                    ('font-family', "'Times New Roman', serif"),
                    ('font-weight', 'bold'),
                    ('font-size', '17px'),
                    ('background-color', '#e6f2ff'),
                    ('border', '1px solid #e0e0e0')
                ]
            }
        ])
        .hide(axis="index")
        .to_html(escape=False)
    )

    html_table = html_table.replace('width="100%"', "")
    html_table = html_table.replace(
        '<table',
        '<table style="width: 100% !important; min-width:100%; border-collapse: collapse; margin:0; table-layout: fixed;"'
    )

    # 外部容器包裹渲染
    st.markdown(f'<div style="width: 100%; max-height: 480px; overflow-y: auto;">{html_table}</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    if predict_btn:
        # 严格按照特征顺序提取并转换数据
        feature_values = [input_dict[feat] for feat in feature_list]
        features = np.array([feature_values], dtype=float)

        predicted_class = model.predict(features)[0]
        predicted_proba = model.predict_proba(features)[0]
        prob_1 = predicted_proba[1]
        prob_1_pct = prob_1 * 100

        chart_color = '#E53935'

        # ==========================================
        # 新增：创建两个子列，实现卡片与图表并排同行
        # ==========================================
        res_col1, res_col2 = st.columns([1, 1])  # 比例 1:1，你可以改成 [1.2, 1] 来调整左右宽度占比

        # --- 左侧子列：风险警报卡片 ---
        # --- 左侧子列：风险警报卡片 ---
        # ==========================================
        # 新增：将标题移出警示框，与右侧标题完美水平对齐
        # ==========================================
        res_col1, res_col2 = st.columns([1, 1])

        # --- 左侧子列：独立的标题 + 风险建议框 ---
        # --- 左侧子列：独立的标题 + 风险建议框 ---
        with res_col1:
            if predicted_class == 1:
                st.markdown(
                    '<h4 style="text-align:center; font-family:Times New Roman; font-size:1.4rem; font-weight:bold; color:#c00000; margin:10px 0 0 0;">High Mortality Risk</h4>',
                    unsafe_allow_html=True
                )
                st.markdown(
                    '''
                    <div style="height:200px; display:flex; justify-content:center; align-items:center; text-align:center; padding:16px; background:#ffe6e6; border:2px solid #d32f2f; border-radius:8px; box-sizing:border-box; margin-top:10px;">
                        <p style="font-family:'Times New Roman',serif; font-size:1.3rem; color:#222222; margin:0;">High risk of ICU mortality. Immediate critical care intervention, multi-disciplinary consultation, and organ function support are strongly recommended.</p>
                    </div>
                    ''', unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<h4 style="text-align:center; font-family:Times New Roman; font-size:1.4rem; font-weight:bold; color:#1b5e20; margin:10px 0 0 0;">High Survival Probability</h4>',
                    unsafe_allow_html=True
                )
                st.markdown(
                    '''
                    <div style="height:200px; display:flex; justify-content:center; align-items:center; text-align:center; padding:16px; background:#e6f9e6; border:2px solid #2e7d32; border-radius:8px; box-sizing:border-box; margin-top:10px;">
                        <p style="font-family:'Times New Roman',serif; font-size:1.3rem; color:#222222; margin:0;">Low mortality risk predicted. Continue current therapeutic regimen and routine ICU monitoring.</p>
                    </div>
                    ''', unsafe_allow_html=True
                )

        # --- 右侧子列：独立的标题 + 环形概率图 ---
        with res_col2:
            # 标题设置与左侧完全一致的字号(1.4rem)和上边距(margin:10px)，实现绝对对齐
            st.markdown(
                '<h4 style="text-align:center; font-family:Times New Roman; font-size:1.4rem; font-weight:bold; color:#333333; margin:10px 0 0 0;">Probability</h4>',
                unsafe_allow_html=True)

            fig_donut = go.Figure(data=[go.Pie(
                labels=['High Risk', 'Low Risk'],
                values=[prob_1_pct, 100 - prob_1_pct],
                hole=0.75,
                marker_colors=[chart_color, '#E5E5E5'],
                textinfo='none',
                hoverinfo='label+percent'
            )])

            # 图表高度设为 200，与左侧的彩色建议框高度 200px 完全呼应
            fig_donut.update_layout(
                showlegend=False,
                margin=dict(t=10, b=10, l=10, r=10),
                height=200,
                font={"family": "Times New Roman"},
                annotations=[dict(
                    text=f"{prob_1_pct:.1f}%",
                    x=0.5, y=0.5,
                    font_size=26,
                    showarrow=False,
                    font=dict(color='#333', family="Times New Roman")
                )]
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        st.markdown("---")

        #st.markdown("---")

        # ==========================================
        # SHAP 水平条形图展现 (保持在下方占据整行宽度)
        # ==========================================
        st.markdown(
            '<h4 style="text-align:center; font-family:Times New Roman; font-size:1.6rem; margin:10px 0;">SHAP Feature Contribution</h4>',
            unsafe_allow_html=True)
        st.markdown(
            '<p style="text-align:center; font-family:Times New Roman; font-size:1.2rem; color:#444; margin:0 0 10px 0;">Bars show each feature\'s contribution to high risk for this specific patient.</p>',
            unsafe_allow_html=True)

        shap_values = explainer.shap_values(features)

        if isinstance(shap_values, list):
            shap_class1 = shap_values[1][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_class1 = shap_values[0, :, 1]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 2:
            shap_class1 = shap_values[0] if shap_values.shape[0] == 1 else shap_values[:, 1]
        else:
            shap_class1 = np.array(shap_values).flatten()

        shap_class1 = np.array(shap_class1).flatten()[:len(feature_list)]

        shap_df = pd.DataFrame({
            'Feature': [feature_display[feat] for feat in feature_list],
            'Value': feature_values,
            'SHAP Contribution': shap_class1
        })
        shap_sorted_bar = shap_df.reindex(
            shap_df['SHAP Contribution'].abs().sort_values(ascending=True).index
        )

        fig_shap = px.bar(
            shap_sorted_bar,
            x='SHAP Contribution',
            y='Feature',
            orientation='h'
        )
        fig_shap.update_traces(
            marker_color=['#E53935' if val > 0 else '#1f77b4' for val in shap_sorted_bar['SHAP Contribution']]
        )
        fig_shap.update_layout(
            margin=dict(t=10, b=20, l=0, r=0),
            height=650,
            xaxis_title="SHAP Value (log-odds)",
            yaxis_title="",
            plot_bgcolor='rgba(0,0,0,0)',
            font={"family": "Times New Roman"}
        )
        fig_shap.update_xaxes(showgrid=True, gridwidth=1, gridcolor='LightGray')
        st.plotly_chart(fig_shap, use_container_width=True)