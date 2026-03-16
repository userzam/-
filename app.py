import streamlit as st
import requests
from PIL import Image
import io

st.set_page_config(
    page_title="花卉智能识别系统",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000/predict"

st.markdown("""
<style>
* {font-family: "Microsoft YaHei", sans-serif; margin:0; padding:0; box-sizing:border-box;}
.main {background: linear-gradient(135deg, #f0f4ff 0%, #e8f0fe 100%); padding:2rem; min-height:100vh;}
.title-container {text-align:center; margin-bottom:2.5rem; padding:2rem; background:linear-gradient(90deg, #4361ee 0%, #3a0ca3 100%); border-radius:20px; box-shadow:0 10px 40px rgba(67,97,238,0.25); position:relative; overflow:hidden;}
.title-container::before {content:""; position:absolute; top:0; left:-50%; width:200%; height:100%; background:linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent); animation:shine 8s infinite linear;}
@keyframes shine {0%{transform:translateX(-100%);}100%{transform:translateX(100%);}}
.main-title {font-size:2.8rem; font-weight:800; color:white; margin-bottom:0.5rem; text-shadow:0 3px 10px rgba(0,0,0,0.2); position:relative; z-index:1;}
.subtitle {font-size:1.1rem; color:rgba(255,255,255,0.9); font-weight:400; position:relative; z-index:1;}
.card {background:white; border-radius:20px; padding:2.2rem; margin-bottom:2rem; box-shadow:0 8px 30px rgba(0,0,0,0.06); border:none; transition:all 0.3s ease;}
.card:hover {transform:translateY(-4px); box-shadow:0 12px 35px rgba(0,0,0,0.1);}
.result-card {background:linear-gradient(135deg, #4361ee 0%, #3a0ca3 100%); border-radius:20px; padding:2.2rem; text-align:center; color:white; box-shadow:0 10px 35px rgba(67,97,238,0.25); margin-bottom:1.8rem;}
.stButton>button {background:linear-gradient(90deg, #4361ee 0%, #3a0ca3 100%); color:white; border:none; border-radius:50px; padding:0.9rem 2.4rem; font-size:1.05rem; font-weight:600; box-shadow:0 6px 18px rgba(67,97,238,0.25); transition:all 0.3s ease; width:100%;}
.stButton>button:hover {transform:translateY(-3px); box-shadow:0 8px 22px rgba(67,97,238,0.35); background:linear-gradient(90deg, #3a56d4 0%, #310a8a 100%);}
.camera-container {border-radius:20px; overflow:hidden; border:4px solid white; box-shadow:0 10px 30px rgba(0,0,0,0.1); margin:1.2rem 0;}
.progress-container {margin:16px 0;}
.progress-label {display:flex; justify-content:space-between; margin-bottom:8px; font-weight:600; color:#2d3748; font-size:0.95rem;}
.progress-bar {height:14px; border-radius:20px; background-color:#f1f5f9; overflow:hidden;}
.progress-fill {height:100%; border-radius:20px; background:linear-gradient(90deg, #4361ee, #3a0ca3); transition:width 0.6s cubic-bezier(0.34,1.56,0.64,1);}
.stTabs [data-baseweb="tab-list"] {gap:1.5rem; justify-content:center; margin-bottom:2rem;}
.stTabs [data-baseweb="tab"] {background-color:white; padding:1rem 2.5rem; border-radius:50px; font-size:1.05rem; font-weight:600; color:#4361ee; box-shadow:0 4px 12px rgba(0,0,0,0.05); transition:all 0.2s ease;}
.stTabs [data-baseweb="tab"][aria-selected="true"] {background:linear-gradient(90deg, #4361ee 0%, #3a0ca3 100%); color:white; box-shadow:0 6px 18px rgba(67,97,238,0.25);}
.stFileUploader {padding:2.2rem; border:2px dashed #4361ee; border-radius:20px; text-align:center; margin:1.2rem 0; transition:all 0.3s ease; background:rgba(67,97,238,0.03);}
.stFileUploader:hover {background-color:rgba(67,97,238,0.06); border-color:#3a0ca3;}
[data-testid="stImage"] {border-radius:16px; overflow:hidden; box-shadow:0 6px 20px rgba(0,0,0,0.08);}
#MainMenu {visibility:hidden;} footer {visibility:hidden;} header {visibility:hidden;}
h3 {margin-bottom:1rem !important; color:#2d3748 !important; font-weight:700 !important;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="title-container">
    <h1 class="main-title">🌸 花卉智能识别系统</h1>
    <p class="subtitle">AI 精准识别 · 20 种常见花卉 · 上传 / 拍摄双模式</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["📤 上传图片识别", "📷 实时拍摄识别"])

with tab1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📁 上传花卉图片")
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png", "webp"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, use_column_width=True, caption="上传的花卉图片")

        with col2:
            if st.button("开始识别"):
                with st.spinner("🔍 调用AI服务中..."):
                    img_bytes = io.BytesIO()
                    image.save(img_bytes, format='JPEG')
                    files = {"file": ("image.jpg", img_bytes.getvalue(), "image/jpeg")}
                    try:
                        res = requests.post(API_URL, files=files)
                        result = res.json()

                        st.markdown(
                            f"""<div class="result-card"><h2>{result['pred_class']}</h2><p>置信度: {result['confidence']:.2%}</p></div>""",
                            unsafe_allow_html=True)
                        st.markdown("### 📋 Top-5 识别结果")
                        for i, item in enumerate(result['top5']):
                            pct = item['confidence'] * 100
                            st.markdown(f"""
                            <div class="progress-container">
                                <div class="progress-label"><span>{i + 1}. {item['class']}</span><span>{pct:.1f}%</span></div>
                                <div class="progress-bar"><div class="progress-fill" style="width:{pct}%"></div></div>
                            </div>""", unsafe_allow_html=True)

                        st.markdown("### 🌿 花卉详细介绍")
                        st.markdown(
                            f"""<div class="card" style="line-height:1.8; white-space:pre-wrap;">{result['intro']}</div>""",
                            unsafe_allow_html=True)
                    except:
                        st.error("❌ 连接后端服务失败，请检查服务是否启动")
    st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🎥 摄像头拍摄识别")
    camera_img = st.camera_input("点击拍摄按钮拍摄花卉照片")

    if camera_img is not None:
        col1, col2 = st.columns(2)
        with col1:
            image = Image.open(camera_img).convert('RGB')
            st.image(image, use_column_width=True, caption="拍摄的花卉照片")

        with col2:
            if st.button("识别拍摄照片"):
                with st.spinner("🔍 调用AI服务中..."):
                    img_bytes = io.BytesIO(camera_img.getvalue())
                    files = {"file": ("camera.jpg", img_bytes, "image/jpeg")}
                    try:
                        res = requests.post(API_URL, files=files)
                        result = res.json()

                        st.markdown(
                            f"""<div class="result-card"><h2>{result['pred_class']}</h2><p>置信度: {result['confidence']:.2%}</p></div>""",
                            unsafe_allow_html=True)
                        for i, item in enumerate(result['top5']):
                            pct = item['confidence'] * 100
                            st.markdown(f"""
                            <div class="progress-container">
                                <div class="progress-label"><span>{i + 1}. {item['class']}</span><span>{pct:.1f}%</span></div>
                                <div class="progress-bar"><div class="progress-fill" style="width:{pct}%"></div></div>
                            </div>""", unsafe_allow_html=True)

                        st.markdown("### 🌿 花卉详细介绍")
                        st.markdown(
                            f"""<div class="card" style="line-height:1.8; white-space:pre-wrap;">{result['intro']}</div>""",
                            unsafe_allow_html=True)
                    except:
                        st.error("❌ 连接后端服务失败，请检查服务是否启动")
    st.markdown('</div>', unsafe_allow_html=True)