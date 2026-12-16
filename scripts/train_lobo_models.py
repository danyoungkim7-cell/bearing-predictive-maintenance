"""LOBO 시연 모델 생성.

경보가 울린 12개 베어링마다 그 베어링을 학습에서 뺀 GBM을 만들어
checkpoints/final/lobo_rul_gbm.joblib 에 저장한다. 대시보드의 "검증 모드"가 이 모델을 쓴다.
학습 데이터와 설정은 12번 노트북의 LOBO 평가(src.rul.run_gbm_lobo)와 같다.

실행 (프로젝트 루트): python -m scripts.train_lobo_models
"""
import joblib

from src.config import (
    ROOT, BEARINGS, GBM_PARAMS, BASE_START, BASE_END, INTERVAL_MIN,
    RMS_THRESHOLD, RMS_SMOOTH, RMS_PERSIST
)
from src.features import FEATS, extract_features, normalize_by_own_baseline
from src.alarm import detect_fpt_rms
from src.rul import fit_lobo_models


def main():
    data = {b: extract_features(b) for b in BEARINGS}
    fpt_map = {b: detect_fpt_rms(data[b]['rms']) for b in BEARINGS}
    norm_map = {b: normalize_by_own_baseline(data[b]) for b in BEARINGS}

    models = fit_lobo_models(fpt_map, norm_map)
    assert len(models) == 12

    bundle = {
        'models': models,
        'model_type': 'HistGradientBoostingRegressor',
        'scheme': 'leave-one-bearing-out',
        'features': FEATS,
        'input_dim': 40,
        'excluded_bearing_per_model': {b: b for b in models},
        'gbm_params': GBM_PARAMS,
        'baseline_start': BASE_START,
        'baseline_end': BASE_END,
        'rms_threshold': RMS_THRESHOLD,
        'rms_smooth': RMS_SMOOTH,
        'rms_persist': RMS_PERSIST,
        'interval_min': INTERVAL_MIN,
        'target_transform': 'log1p',
    }

    path = ROOT / 'checkpoints' / 'final' / 'lobo_rul_gbm.joblib'
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    print('saved', path, '| models:', sorted(models))


if __name__ == '__main__':
    main()
