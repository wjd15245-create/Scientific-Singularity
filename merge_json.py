import os
import json
import pandas as pd

# ---------------------------------------------------------
# [설정] 경로 설정
# ---------------------------------------------------------
BASE_DIR = os.getcwd()
INPUT_FOLDER = os.path.join(BASE_DIR, '02_JSON_Data')
OUTPUT_FOLDER = os.path.join(BASE_DIR, '99_Master_Data')
MASTER_FILE = os.path.join(OUTPUT_FOLDER, 'Master_Knowledge_Graph.json')
SUMMARY_CSV = os.path.join(OUTPUT_FOLDER, 'Data_Summary.csv')

def merge_json_files():
    # 1. 결과 폴더 생성
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    all_papers = []
    
    # 2. JSON 파일 목록 읽기
    if not os.path.exists(INPUT_FOLDER):
        print(f"❌ Error: '{INPUT_FOLDER}' 폴더가 없습니다. 폴더명을 확인하세요.")
        return

    json_files = sorted([f for f in os.listdir(INPUT_FOLDER) if f.endswith('.json')])
    print(f"\n🚀 [Phase 1-3] JSON 파일 {len(json_files)}개를 병합합니다...")

    # 3. 하나씩 합치기
    for file in json_files:
        file_path = os.path.join(INPUT_FOLDER, file)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # 리스트면 확장, 딕셔너리면 추가
                if isinstance(data, list):
                    all_papers.extend(data)
                elif isinstance(data, dict):
                    if 'papers' in data:
                        all_papers.extend(data['papers'])
                    else:
                        all_papers.append(data)
                print(f"  - [OK] {file} 병합 완료")
        except Exception as e:
            print(f"  ❌ {file} 로드 실패: {e}")

    # 4. 결과 저장
    if all_papers:
        # JSON 저장
        with open(MASTER_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_papers, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ [병합 완료!] Master DB가 생성되었습니다.")
        print(f"   📂 위치: {MASTER_FILE}")
        print(f"   📊 총 데이터 개수: {len(all_papers)}개 (12개 이상이면 성공!)")
        
        # 엑셀(CSV) 요약본 생성
        try:
            summary = []
            for p in all_papers:
                summary.append({
                    'ID': p.get('Paper_ID', 'N/A'),
                    'Mobility': p.get('Performance_Data', {}).get('Mobility', 'N/A'),
                    'PBTS': p.get('Performance_Data', {}).get('PBTS_Shift', 'N/A'),
                    'Pressure': p.get('Process_Data', {}).get('Deposition_Pressure', 'N/A')
                })
            pd.DataFrame(summary).to_csv(SUMMARY_CSV, index=False, encoding='utf-8-sig')
            print(f"   📑 요약본(CSV) 생성됨: {SUMMARY_CSV}")
        except:
            pass
    else:
        print("\n⚠️ 병합할 데이터가 없습니다. 02_JSON_Data 폴더를 확인해주세요.")

if __name__ == "__main__":
    merge_json_files()