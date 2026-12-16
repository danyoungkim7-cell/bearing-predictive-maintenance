"""경보 이후 잔여수명(RUL) 예측: 입력 구성, GBM, Alarm-age 기준선, Leave-One-Bearing-Out 평가."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import GBM_PARAMS


def build_post_features(norm_df, fpt):
    """경보 이후 각 시점의 입력(40개)과 정답.

    입력 = 정규화 특징 13 + 최근 10회 평균 13 + 최근 10회 변화량 13 + 경보 후 경과 시간 1
    정답 = 고장까지 남은 측정 간격 수 (마지막 측정 = 0)
    """
    L = len(norm_df)
    el = np.arange(L) - fpt
    X = np.hstack([norm_df.to_numpy(),
                   norm_df.rolling(10, min_periods=1).mean().to_numpy(),
                   norm_df.diff(10).fillna(0).to_numpy() / 10,
                   el[:, None]])
    y = (L - 1 - np.arange(L)).astype(float)
    return X[fpt:], y[fpt:], el[fpt:]


def make_gbm(**overrides):
    return HistGradientBoostingRegressor(**{**GBM_PARAMS, **overrides})


def fit_gbm(X, y, **overrides):
    """정답을 log1p로 변환해 학습한다 (경보 후 수명이 수 분~수 시간으로 차이가 커서)."""
    return make_gbm(**overrides).fit(X, np.log1p(y))


def predict_gbm(model, X):
    return np.expm1(model.predict(X)).clip(0)


def alarm_age_baseline(train_post_intervals, elapsed):
    """진동을 보지 않는 기준선: 학습 베어링의 경보 후 간격 수 중앙값 − 경보 후 경과 시간."""
    return np.clip(np.median(train_post_intervals) - np.asarray(elapsed), 0, None)


def fit_lobo_models(fpt_map, norm_map, **gbm_overrides):
    """경보가 울린 베어링마다 그 베어링을 뺀 나머지로 학습한 GBM (시연·검증용).

    run_gbm_lobo와 같은 학습 데이터·설정이므로 예측값도 같다.
    반환: {bearing: model}. 미탐지 베어링은 어느 모델의 학습에도 쓰이지 않으므로 키가 없다.
    """
    info = {b: build_post_features(norm_map[b], f) for b, f in fpt_map.items() if f is not None}
    models = {}
    for test in info:
        train = [b for b in info if b != test]
        models[test] = fit_gbm(np.vstack([info[b][0] for b in train]),
                               np.concatenate([info[b][1] for b in train]), **gbm_overrides)
    return models


def run_gbm_lobo(fpt_map, norm_map, **gbm_overrides):
    """경보가 울린 베어링마다, 나머지 경보 베어링으로 학습한 GBM의 예측 (Leave-One-Bearing-Out).

    fpt_map : {bearing: FPT 또는 None}. None(미탐지)은 학습·평가에서 제외한다.
    반환    : {bearing: {'fpt', 'y', 'el', 'gbm', 'alarm_age'}}
    """
    info = {b: build_post_features(norm_map[b], f) for b, f in fpt_map.items() if f is not None}
    life = {b: len(norm_map[b]) for b in info}
    out = {}
    for test in info:
        train = [b for b in info if b != test]
        model = fit_gbm(np.vstack([info[b][0] for b in train]), np.concatenate([info[b][1] for b in train]),
                        **gbm_overrides)
        X, y, el = info[test]
        out[test] = {'fpt': fpt_map[test], 'y': y, 'el': el,
                     'gbm': predict_gbm(model, X),
                     'alarm_age': alarm_age_baseline([life[b] - 1 - fpt_map[b] for b in train], el)}
    return out
