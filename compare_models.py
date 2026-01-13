import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt

# 설정
BASE_DIR = os.getcwd()
INPUT_DIR = os.path.join(BASE_DIR, '03_Model_Input')
MODEL_DIR = os.path.join(BASE_DIR, '04_Trained_Model')
IMG_PATH = os.path.join(MODEL_DIR, 'comparison_plot.png')

# 1. 데이터 로드
X_df = pd.read_csv(os.path.join(INPUT_DIR, 'X_train.csv'))
y_df = pd.read_csv(os.path.join(INPUT_DIR, 'y_train.csv'))

# 스케일러 로드
scaler_X = joblib.load(os.path.join(MODEL_DIR, 'scaler_X.pkl'))
scaler_y = joblib.load(os.path.join(MODEL_DIR, 'scaler_y.pkl'))

X_scaled = scaler_X.transform(X_df)
y_scaled = scaler_y.transform(y_df)
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

# 2. 모델 정의 (똑같은 뇌 구조)
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 128), nn.Tanh(),
            nn.Linear(128, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(),
            nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 2)
        )
    def forward(self, x): return self.net(x)

# 3. '멍청한 AI' (Standard DNN) 학습시키기
# 물리 법칙(Physics Loss) 없이 오직 데이터만 외우게 함
print("🚀 [Comparison] 일반 AI(Standard DNN) 학습 시작...")
std_model = PINN()
optimizer = optim.Adam(std_model.parameters(), lr=0.005)
loss_fn = nn.MSELoss()

for epoch in range(2000): # 빠르게 2000번만 학습
    pred = std_model(X_tensor)
    loss = loss_fn(pred, y_tensor)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 4. '우리 AI' (PINN) 불러오기
print("🚀 [Comparison] PINN 모델 로드 중...")
pinn_model = PINN()
pinn_model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best_model_v2.pth')))
pinn_model.eval()

# 5. 진검승부 (시뮬레이션)
# 압력을 아주 낮음 -> 아주 높음으로 변화시키며 테스트 (산소0, 온도300 고정)
p_test = np.logspace(-9, -1, 100)
test_data = np.zeros((100, 3))
test_data[:, 0] = p_test # Pressure
test_data[:, 1] = 0.0    # Oxygen
test_data[:, 2] = 300.0  # Temp

test_scaled = scaler_X.transform(test_data)
test_tensor = torch.tensor(test_scaled, dtype=torch.float32)

with torch.no_grad():
    # 일반 AI 예측
    std_out = std_model(test_tensor).numpy()
    std_res = scaler_y.inverse_transform(std_out)
    
    # PINN 예측
    pinn_out = pinn_model(test_tensor).numpy()
    pinn_res = scaler_y.inverse_transform(pinn_out)

# 6. 그래프 그리기
plt.figure(figsize=(10, 6))
plt.plot(p_test, pinn_res[:, 0], 'r-', linewidth=3, label='Ours (PINN)')
plt.plot(p_test, std_res[:, 0], 'b--', linewidth=2, alpha=0.7, label='Standard AI (DNN)')

# Park_2025 포인트 표시
plt.scatter([3.7e-8], [134], color='green', s=150, zorder=5, marker='*', label='Reference (Park_2025)')

plt.xscale('log')
plt.xlabel('Deposition Pressure (Torr)', fontsize=12)
plt.ylabel('Mobility (cm2/Vs)', fontsize=12)
plt.title('Performance Comparison: PINN vs Standard AI', fontsize=15)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# 저장
plt.savefig(IMG_PATH)
print(f"✅ 비교 그래프 저장 완료: {IMG_PATH}")