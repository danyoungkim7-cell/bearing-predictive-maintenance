"""경로와 공통 상수. 노트북은 프로젝트 루트에서 실행한다고 가정한다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR_PATH = ROOT / 'data' / 'processed' / 'sr_oiada'      # 06번 노트북 산출물 (histogram, fft)
RAW_PATH = ROOT / 'data' / 'FEMTOBearingDataSet'          # 원본 CSV
RESULTS_PATH = ROOT / 'results'

BEARINGS = [f'Bearing{c}_{i}' for c, n in [(1, 7), (2, 7), (3, 3)] for i in range(1, n + 1)]
LEARNING_SET = {'Bearing1_1', 'Bearing1_2', 'Bearing2_1', 'Bearing2_2', 'Bearing3_1', 'Bearing3_2'}
CONDITION = {1: '1800rpm / 4000N', 2: '1650rpm / 4200N', 3: '1500rpm / 5000N'}

INTERVAL_MIN = 10 / 60          # 측정 간격 10초 (분 단위)
BASE_START, BASE_END = 10, 110  # 정상 기준 구간: 10~109번째 측정 (0~9번째는 길들이기 구간)

# RMS 경보 규칙 (12번 노트북에서 확정)
RMS_THRESHOLD = 2.0             # 정상 기준 대비 RMS 비율
RMS_SMOOTH = 10                 # 이동 중앙값 길이
RMS_PERSIST = 10                # 연속 초과 횟수

# 급등 감지 (대시보드 표시 전용, 경보·RUL 활성화·평가에는 쓰지 않음)
# 지속 조건 경보가 놓치는 급격한 고장을 화면에 "정상"처럼 보이지 않게 하기 위한 규칙.
# 17개 베어링을 모두 본 뒤 정한 탐색적 기준: 정상 구간 오탐 0건, 미탐지 5개 중 4개 표시(기록 종료 0~1.2분 전).
SURGE_THRESHOLD = 4.0           # 순간 RMS / 정상 기준값
SURGE_PERSIST = 2               # 연속 초과 횟수

# GBM 설정 (12번 노트북에서 확정, 변경하지 않음)
GBM_PARAMS = dict(max_iter=300, learning_rate=0.05, loss='absolute_error', random_state=0)


def raw_dir(bearing):
    """원본 CSV 폴더. Learning_set 6개 외에는 Full_Test_Set(고장까지 전체 기록)."""
    sub = 'Training_set/Learning_set' if bearing in LEARNING_SET else 'Validation_Set/Full_Test_Set'
    return RAW_PATH / sub / bearing
