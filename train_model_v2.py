import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------
# [설정] V2: 챔피언 데이터 가중치 강화 버전
# ---------------------------------------------------------
BASE_DIR = os.getcwd()
INPUT_DIR = os.path.join(BASE_DIR, '03_Model_Input')
MODEL_DIR = os.path.join(BASE_DIR, '04_Trained_Model')

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# ---------------------------------------------------------
# [1] 데이터 로드 및 "챔피언 복제" (Data Augmentation)
# ---------------------------------------------------------
print("🚀 [Phase 2] Data Loading & Augmentation...")
X_df = pd.read_csv(os.path.join(INPUT_DIR, 'X_train.csv'))
y_df = pd.read_csv(os.path.join(INPUT_DIR, 'y_train.csv'))

# ★ 핵심 전략: 이동도가 높은 데이터(80 이상)를 찾아 20배로 복사함 ★
high_mobility_indices = y_df[y_df['Mobility'] > 80].index
if len(high_mobility_indices) > 0:
    print(f"  👉 고성능 데이터 {len(high_mobility_indices)}개 발견! 중요 데이터로 인식하여 20배 복제합니다.")
    X_high = X_df.loc[high_mobility_indices]
    y_high = y_df.loc[high_mobility_indices]
    
    # 데이터프레임에 20번 붙여넣기
    for _ in range(20):
        X_df = pd.concat([X_df, X_high], axis=0)
        y_df = pd.concat([y_df, y_high], axis=0)
    
    print(f"  👉 데이터 뻥튀기 완료: 총 데이터 개수 {len(X_df)}개로 증가")
else:
    print("  ⚠️ 고성능 데이터를 못 찾았습니다. 기준을 확인하세요.")

# 스케일링
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X_df)
y_scaled = scaler_y.fit_transform(y_df)

X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

# 스케일러 저장
joblib.dump(scaler_X, os.path.join(MODEL_DIR, 'scaler_X.pkl'))
joblib.dump(scaler_y, os.path.join(MODEL_DIR, 'scaler_y.pkl'))

# ---------------------------------------------------------
# [2] 모델 설계 (더 깊게, 더 넓게 수정)
# ---------------------------------------------------------
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        # 3 -> 128 -> 256 -> 128 -> 64 -> 2 (뇌세포 용량 2배 증가)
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

model = PINN()
optimizer = optim.Adam(model.parameters(), lr=0.001) # 학습률을 조금 낮춰서 정밀하게

# ---------------------------------------------------------
# [3] 물리 손실 함수 (규제 강화)
# ---------------------------------------------------------
def physics_loss(predictions):
    mob_pred = predictions[:, 0]
    # 이동도 음수 금지 (강력한 처벌)
    loss_neg = torch.mean(torch.relu(-mob_pred)) * 100.0
    return loss_neg

# ---------------------------------------------------------
# [4] 학습 (Epoch 10,000회로 증가)
# ---------------------------------------------------------
print("\n🧠 [Training V2] 집중 학습 시작 (Epochs: 10,000)...")
epochs = 10000

for epoch in range(epochs):
    y_pred = model(X_tensor)
    
    loss_data = nn.MSELoss()(y_pred, y_tensor)
    loss_phy = physics_loss(y_pred)
    
    # 데이터 오차에 더 집중하도록 가중치 조절
    total_loss = loss_data + (0.01 * loss_phy)

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
    
    if epoch % 2000 == 0:
        print(f"  Epoch {epoch}/{epochs} | Loss: {total_loss.item():.6f}")

# ---------------------------------------------------------
# [5] 검증
# ---------------------------------------------------------
torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'best_model_v2.pth'))

print("\n🔎 [재검증] Park_2025 (Champion) 조건 시뮬레이션:")
# Pressure=3.7e-8, O2=0, Temp=300
test_input = np.array([[3.7e-8, 0.0, 300.0]]) 
test_scaled = scaler_X.transform(test_input)
test_tensor = torch.tensor(test_scaled, dtype=torch.float32)

with torch.no_grad():
    pred_scaled = model(test_tensor).numpy()
    pred_actual = scaler_y.inverse_transform(pred_scaled)

print(f"  ▶ 입력 조건: UHV(3.7e-8 Torr), 산소 0%, 온도 300도")
print(f"  ▶ AI 예측값: Mobility = {pred_actual[0][0]:.2f} cm2/Vs (Target: 134)")
print(f"  ▶ AI 예측값: Stability = {pred_actual[0][1]:.2f} V")

if pred_actual[0][0] > 100:
    print("  🏆 [SUCCESS] AI가 드디어 고이동도 영역을 깨우쳤습니다!")
else:
    print("  ⚠️ 아직도 보수적이네요. 데이터 복사 배율을 더 늘려야 합니다.")