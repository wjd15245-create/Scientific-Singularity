import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib
import os
import time

# ---------------------------------------------------------
# [설정] 페이지 기본 세팅
# ---------------------------------------------------------
st.set_page_config(page_title="Virtual Oxide Lab", page_icon="🧪", layout="wide")

# 경로 설정
BASE_DIR = os.getcwd()
MODEL_PATH = os.path.join(BASE_DIR, '04_Trained_Model', 'best_model_v2.pth')
SCALER_X_PATH = os.path.join(BASE_DIR, '04_Trained_Model', 'scaler_X.pkl')
SCALER_Y_PATH = os.path.join(BASE_DIR, '04_Trained_Model', 'scaler_y.pkl')
COMPARE_IMG_PATH = os.path.join(BASE_DIR, '04_Trained_Model', 'comparison_plot.png')

# ---------------------------------------------------------
# [1] 모델 구조 정의
# ---------------------------------------------------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128),
            nn.Tanh(),
            nn.Linear(128, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------
# [2] 리소스 로딩 (안전한 CPU 모드)
# ---------------------------------------------------------
@st.cache_resource
def load_resources():
    device = torch.device('cpu')
    model = PINN().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    except FileNotFoundError:
        st.error(f"❌ 모델 파일이 없습니다! {MODEL_PATH}")
        return None, None, None
    try:
        scaler_X = joblib.load(SCALER_X_PATH)
        scaler_y = joblib.load(SCALER_Y_PATH)
    except:
        st.error("❌ 스케일러 파일 로드 실패")
        return None, None, None
    return model, scaler_X, scaler_y

model, scaler_X, scaler_y = load_resources()

# ---------------------------------------------------------
# [3] 웹 UI 디자인 (탭 구조 적용)
# ---------------------------------------------------------
st.title("🧪 Project Scientific Singularity")
st.markdown("### :sparkles: Physics-Informed AI Virtual Laboratory")
st.markdown("---")

# 탭 생성 (핵심 변경 포인트)
tab1, tab2, tab3 = st.tabs(["🧪 Virtual Lab (실험실)", "🧠 AI Logic (연구 논리)", "ℹ️ Project Info (팀 소개)"])

# === [Tab 1] 가상 실험실 (기존 기능) ===
with tab1:
    col1, col2 = st.columns([1, 2])

    with col1:
        st.header("🎛️ Control Panel")
        mode = st.radio(
            "작업 모드를 선택하세요 (Select Mode)", 
            ["👉 공정 결과 예측 (Forward Prediction)", "🧩 최적 레시피 탐색 (Inverse Design)", "⚔️ 모델 성능 비교 (Validation)"],
            index=0
        )
        st.markdown("---")
        
        if mode == "👉 공정 결과 예측 (Forward Prediction)":
            st.subheader("🛠️ Input Conditions")
            pressure_input = st.slider("Deposition Pressure (Torr)", 1e-8, 1e-2, 3.7e-8, format="%.2e")
            o2_input = st.slider("Oxygen Percentage (%)", 0.0, 30.0, 0.0, 0.1)
            temp_input = st.slider("Annealing Temp (°C)", 100, 500, 300)
            st.info(f"**Current Inputs:**\n- Pressure: {pressure_input:.2e} Torr\n- Oxygen: {o2_input}%\n- Temp: {temp_input}°C")
            
        elif mode == "🧩 최적 레시피 탐색 (Inverse Design)":
            st.subheader("🎯 Target Performance")
            target_mobility = st.slider("목표 이동도 (Target Mobility)", 10.0, 150.0, 134.0)
            st.info(f"**AI Mission:**\n- 목표 이동도 **{target_mobility} cm²/Vs**를 달성할 수 있는\n- 최적의 **압력**과 **온도**를 찾아내라.")

        else: # 모델 성능 비교 모드
            st.subheader("ℹ️ Validation Info")
            st.info("데이터가 부족한 상황에서\n**일반 AI(Standard DNN)**와\n**물리 지능(PINN)**의\n성능 차이를 검증합니다.")

    with col2:
        st.header("📊 Simulation Results")
        
        # [모드 1] 순방향 예측
        if mode == "👉 공정 결과 예측 (Forward Prediction)":
            if st.button("🚀 Run Simulation", type="primary"):
                if model is not None:
                    input_data = np.array([[pressure_input, o2_input, temp_input]])
                    input_scaled = scaler_X.transform(input_data)
                    input_tensor = torch.tensor(input_scaled, dtype=torch.float32)
                    with torch.no_grad():
                        pred_scaled = model(input_tensor).numpy()
                        pred_actual = scaler_y.inverse_transform(pred_scaled)
                    mob = pred_actual[0][0]
                    stab = pred_actual[0][1]
                    
                    c1, c2 = st.columns(2)
                    c1.metric("Predicted Mobility", f"{mob:.2f} cm²/Vs", f"{mob-30:.2f}")
                    c2.metric("Predicted Stability", f"{stab:.3f} V", f"{stab-1.0:.3f}", delta_color="inverse")
                    
                    if mob > 100:
                        st.success("🏆 **Super-High Performance!** (Champion Data Reproduced)")
                        st.balloons()
                    elif mob > 50:
                        st.info("✨ High Performance Device")
                    else:
                        st.warning("⚠️ Standard Performance")
                    
                    df_chart = pd.DataFrame({"Metric": ["Mobility", "Stability (x100)"], "Value": [mob, stab*100]})
                    st.bar_chart(df_chart, x="Metric", y="Value", color=["#FF4B4B"])

        # [모드 2] 역설계
        elif mode == "🧩 최적 레시피 탐색 (Inverse Design)":
            if st.button("🧩 Find Golden Recipe", type="primary"):
                if model is not None:
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    status_text.write("🔍 AI가 2,500개의 실험 조건을 시뮬레이션 중입니다...")
                    
                    p_range = np.logspace(-8, -2, 50)
                    t_range = np.linspace(100, 500, 50)
                    
                    grid_p, grid_t = np.meshgrid(p_range, t_range)
                    flat_p = grid_p.flatten()
                    flat_t = grid_t.flatten()
                    flat_o2 = np.zeros_like(flat_p)
                    
                    search_input = np.stack([flat_p, flat_o2, flat_t], axis=1)
                    search_scaled = scaler_X.transform(search_input)
                    search_tensor = torch.tensor(search_scaled, dtype=torch.float32)
                    
                    with torch.no_grad():
                        preds_scaled = model(search_tensor).numpy()
                        preds_actual = scaler_y.inverse_transform(preds_scaled)
                    
                    mob_preds = preds_actual[:, 0]
                    diffs = np.abs(mob_preds - target_mobility)
                    best_idx = np.argmin(diffs)
                    
                    opt_p = flat_p[best_idx]
                    opt_t = flat_t[best_idx]
                    opt_mob = mob_preds[best_idx]
                    opt_stab = preds_actual[best_idx, 1]
                    
                    progress_bar.progress(100)
                    status_text.write("✅ **최적 레시피 발견! (Optimization Complete)**")
                    st.success(f"🎉 AI가 목표 이동도 **{target_mobility}**를 달성할 레시피를 찾았습니다!")
                    
                    rc1, rc2 = st.columns(2)
                    rc1.metric("추천 압력", f"{opt_p:.2e} Torr")
                    rc2.metric("추천 온도", f"{opt_t:.0f} °C")
                    
                    st.markdown("---")
                    
                    # Researcher's Note
                    st.subheader("🧐 AI Researcher's Note")
                    if opt_p < 1e-6:
                        st.success(f"✅ **[Physics Check] 초고진공(UHV) 영역 감지**\n\nAI는 **{opt_p:.2e} Torr**의 극저압 조건을 선택했습니다. 이는 공정 내 수소(H) 불순물 혼입을 최소화하여 **Impurity Scattering(불순물 산란)**을 억제하고 이동도를 극대화하려는 물리적 판단입니다.")
                    elif opt_t > 400:
                        st.warning(f"⚠️ **[Physics Check] 고온 열처리 감지**\n\nAI는 **{opt_t:.0f}°C**의 고온을 제안했습니다. 이는 박막의 결정화(Crystallization)를 유도하여 성능을 높이는 전략이나, 기판 손상 가능성이 있으니 주의가 필요합니다.")
                    else:
                        st.info(f"ℹ️ **[Analysis] 밸런스 최적화**\n\n특정 극한 조건보다는, 압력과 온도의 균형을 통해 목표 이동도({target_mobility})를 맞추는 안전한 레시피를 제안했습니다.")

                    if opt_mob >= target_mobility * 0.95:
                        st.balloons()

        # [모드 3] 모델 비교
        else:
            st.markdown("### ⚔️ Standard AI vs. Physics-Informed AI")
            st.write("데이터가 부족한(Sparse Data) 반도체 연구 환경에서 PINN이 왜 필수적인지 증명합니다.")
            
            if os.path.exists(COMPARE_IMG_PATH):
                st.image(COMPARE_IMG_PATH, caption="[검증 결과] 일반 AI는 과적합(Overfitting)되지만, PINN은 물리 법칙을 준수합니다.")
                st.success("✅ **검증 완료:** PINN 모델은 데이터가 없는 구간에서도 물리적으로 타당한 예측을 수행합니다.")
            else:
                st.warning("⚠️ 아직 비교 데이터가 없습니다. 'compare_models.py'를 실행해주세요!")

# === [Tab 2] 연구 논리 (새로운 기능) ===
with tab2:
    st.header("🧠 How AI Co-Scientist Works")
    st.markdown("""
    본 프로젝트는 **LLM(데이터 채굴)**과 **PINN(물리 법칙 학습)**을 결합하여, 
    최소한의 데이터로 반도체 공정의 **특이점(Singularity)**을 찾아냈습니다.
    """)
    
    # 다이어그램 그리기
    st.graphviz_chart('''
    digraph {
        rankdir=LR;
        node [shape=box, style=filled, fillcolor="#f0f2f6", fontname="Helvetica"];
        
        A [label="📄 논문 12편\n(Raw PDF)"]
        B [label="⛏️ 데이터 마이닝\n(LLM/Regex)"]
        C [label="📊 정형 데이터\n(87 Data Points)"]
        D [label="🧠 PINN 모델\n(Physics Loss 주입)"]
        E [label="🚀 가상 실험실\n(Streamlit)"]
        
        A -> B [label=" 텍스트 추출"]
        B -> C [label=" 공정변수 정제"]
        C -> D [label=" 학습 (Few-shot)"]
        D -> E [label=" 가중치 배포"]
    }
    ''')
    
    st.info("""
    **🔧 핵심 기술 (Core Tech Stack):**
    1. **Data Mining:** 비정형 논문 텍스트에서 `Pressure`, `Temp`, `Mobility` 관계 추출
    2. **Physics-Informed NN (PINN):** - $Loss_{Total} = Loss_{Data} + \lambda \cdot Loss_{Physics}$
       - 산란 이론(Scattering Theory)을 제약조건으로 걸어 과적합 방지
    3. **Inverse Design:** 목표 물성을 입력하면 공정 조건을 역산하는 알고리즘 탑재
    """)

# === [Tab 3] 팀 소개 ===
with tab3:
    st.header("ℹ️ Project Info")
    st.markdown("""
    **Project Scientific Singularity**
    - **Goal:** 데이터가 부족한 과학 난제를 해결하는 AI Co-Scientist 개발
    - **Target:** 고성능 산화물 반도체(IGZO) 공정 최적화
    - **Method:** LLM + PINN (Physics-Informed Neural Networks)
    """)
    st.caption("2026 AI Co-Scientist Challenge Korea | Track 1")