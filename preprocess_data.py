import os
import json
import re
import pandas as pd
import numpy as np

# ---------------------------------------------------------
# [설정] 경로 설정
# ---------------------------------------------------------
BASE_DIR = os.getcwd()
INPUT_FILE = os.path.join(BASE_DIR, '99_Master_Data', 'Master_Knowledge_Graph.json')
OUTPUT_DIR = os.path.join(BASE_DIR, '03_Model_Input')

# 결과 저장 폴더 생성
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ---------------------------------------------------------
# [함수] 문자열에서 숫자만 쏙 뽑아내는 함수
# ---------------------------------------------------------
def extract_number(text):
    if pd.isna(text) or text == "null" or text is None:
        return None
    # "3.7e-8", "-1.5", "120" 같은 실수/지수 표기 찾기
    match = re.search(r'[-+]?\d*\.?\d+([eE][-+]?\d+)?', str(text))
    if match:
        return float(match.group())
    return None

# ---------------------------------------------------------
# [메인] 전처리 로직
# ---------------------------------------------------------
def preprocess():
    print("🚀 [Phase 2-1] Master DB 로딩 중...")
    
    # 1. JSON 로드
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: {INPUT_FILE} 파일이 없습니다. merge_json.py를 먼저 실행하세요!")
        return

    # 2. 데이터 평탄화 (JSON -> DataFrame)
    flat_data = []
    for entry in data:
        proc = entry.get('Process_Data', {})
        perf = entry.get('Performance_Data', {})
        
        row = {
            'Paper_ID': entry.get('Paper_ID', 'Unknown'),
            # --- 입력 (X): 공정 변수 ---
            'Pressure': proc.get('Deposition_Pressure', None),
            'O2_Flow': proc.get('O2_Percentage', proc.get('O2_Flow_sccm', None)),
            'Temp': proc.get('Anneal_Temp_C', None),
            'Method': proc.get('Deposition_Method', 'Sputtering'),
            
            # --- 출력 (Y): 성능 변수 ---
            'Mobility': perf.get('Mobility', None),
            'Stability': perf.get('PBTS_Shift', None),
            'SS': perf.get('SS', None)
        }
        flat_data.append(row)

    df = pd.DataFrame(flat_data)
    print(f"  - 원본 데이터 개수: {len(df)}개")

    # 3. 숫자 추출 및 정제 (Cleaning)
    print("🧹 데이터 청소 중 (텍스트 -> 숫자 변환)...")
    cols_to_clean = ['Pressure', 'O2_Flow', 'Temp', 'Mobility', 'Stability', 'SS']
    
    for col in cols_to_clean:
        df[col] = df[col].apply(extract_number)

    # 4. 결측치(NaN) 처리 - 매우 중요!
    # (AI는 빈칸이 있으면 에러납니다. 합리적인 값으로 채웁니다.)
    df['Temp'] = df['Temp'].fillna(300.0)       # 온도 없으면 300도
    df['Pressure'] = df['Pressure'].fillna(1.0) # 압력 없으면 1.0
    df['O2_Flow'] = df['O2_Flow'].fillna(0.0)   # 산소 없으면 0
    df['Stability'] = df['Stability'].fillna(1.0) # 신뢰성 없으면 1.0V (나쁨)으로 가정

    # 이동도(Mobility)가 없는 데이터는 학습 불가 -> 삭제
    df = df.dropna(subset=['Mobility'])
    print(f"  - 유효 데이터 개수: {len(df)}개 (학습 가능)")

    # 5. X, Y 분리 및 저장
    # 입력(X): Pressure, O2, Temp
    X = df[['Pressure', 'O2_Flow', 'Temp']]
    
    # 출력(Y): Mobility, Stability
    Y = df[['Mobility', 'Stability']]

    # CSV 저장
    X.to_csv(os.path.join(OUTPUT_DIR, 'X_train.csv'), index=False)
    Y.to_csv(os.path.join(OUTPUT_DIR, 'y_train.csv'), index=False)
    
    # 전체 데이터도 백업
    df.to_csv(os.path.join(OUTPUT_DIR, 'Full_Processed_Data.csv'), index=False, encoding='utf-8-sig')

    print("\n✅ [전처리 완료!] 학습 데이터가 생성되었습니다.")
    print(f"   📂 저장 위치: {OUTPUT_DIR}")
    print("   👉 X_train.csv (입력), y_train.csv (정답) 확인 완료")

if __name__ == "__main__":
    preprocess()