"""17번 노트북용 LOBO 학습: FPT 라벨 CNN-LSTM vs MAX_RUL=50 CNN-LSTM.

경보가 울린 12개 베어링을 하나씩 빼고 학습한 뒤, 뺀 베어링의 경보(FPT) 이후 구간을 예측한다.
두 모델은 구조·정규화·옵티마이저·에폭이 같고 정답 정의와 학습 구간만 다르다 (설정은 결과를 보기 전에 고정).

- max50 : 수명 전체 창(stride 2), 정답 min(RUL, 50)  (기존 고정 상한 방식)
- fpt   : FPT 이후 창만, 정답 실제 RUL (학습 폴드 최대값으로 스케일)

사후 진단(결과를 본 뒤 원인 확인용, 주 결과를 대체하지 않음):
- SCALE=1  : 학습 폴드로 맞춘 StandardScaler 추가
- WEIGHT=1 : 베어링마다 같은 총 가중치

실행 (프로젝트 루트): python -m scripts.fpt_cnn_lstm_lobo {fpt|max50} {seed}
결과: results/17_fpt_cnn_lstm/{mode}[_scale][_w]_s{seed}.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from src.config import ROOT, BEARINGS, BASE_START, BASE_END, INTERVAL_MIN
from src.alarm import detect_fpt_rms

DATA_PATH = ROOT / 'data' / 'processed' / 'raw_dual_axis_v1'   # 원본 CSV 양축 28개 특징
OUT_PATH = ROOT / 'results' / '17_fpt_cnn_lstm'
WINDOW = 128
EPOCHS, BATCH, STRIDE, LR = 30, 64, 2, 1e-3
MAX_RUL = 50


def load_features():
    return {b: pd.read_csv(DATA_PATH / f'{b}.csv') for b in BEARINGS}


def normalize_dual(df):
    """각 베어링 자신의 정상 기준 구간(10~109)으로 정규화. 크기 특징은 log 비율, 나머지는 z-score.
    src.features.normalize_by_own_baseline과 같은 방식을 양축 28개 특징에 적용한다. 미래 데이터를 쓰지 않는다."""
    ref = df.iloc[BASE_START:BASE_END]
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c.endswith(('_rms', '_peak', '_fft_power')):
            out[c] = np.log(df[c] / ref[c].median())
        else:
            out[c] = (df[c] - ref[c].median()) / (ref[c].std() + 1e-9)
    return out.clip(-50, 50).astype('float32')


def windows(arr, idx, w=WINDOW):
    """idx 시점에서 끝나는 길이 w 창. 앞쪽이 모자라면 첫 측정값으로 채운다 (과거만 사용)."""
    pad = np.vstack([np.repeat(arr[:1], w - 1, 0), arr])
    return np.stack([pad[i:i + w] for i in idx])


def make_model(n_features):
    """05번 노트북과 같은 CNN-LSTM 구조."""
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.Input((WINDOW, n_features)),
        tf.keras.layers.Conv1D(64, 3, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)])


def run(mode, seed, scale=False, weight=False):
    import tensorflow as tf
    raw = load_features()
    X = {b: normalize_dual(raw[b]).to_numpy() for b in BEARINGS}
    L = {b: len(raw[b]) for b in BEARINGS}
    fpt = {b: detect_fpt_rms(raw[b]['h_rms'].to_numpy()) for b in BEARINGS}
    alarm = [b for b in BEARINGS if fpt[b] is not None]
    out = {}
    for test in alarm:
        tf.keras.utils.set_random_seed(seed)
        if mode == 'max50':
            train = [b for b in BEARINGS if b != test]
            idx = {b: np.arange(0, L[b], STRIDE) for b in train}
            ys = {b: np.minimum(L[b] - 1 - idx[b], MAX_RUL) for b in train}
            y_scale = float(MAX_RUL)
        else:
            train = [b for b in alarm if b != test]
            idx = {b: np.arange(fpt[b], L[b]) for b in train}
            ys = {b: L[b] - 1 - idx[b] for b in train}
            y_scale = float(max(y.max() for y in ys.values()))
        if scale:
            cat = np.vstack([X[b] for b in train])
            mu, sd = cat.mean(0), cat.std(0) + 1e-6
            Xs = {b: (X[b] - mu) / sd for b in BEARINGS}
        else:
            Xs = X
        Xtr = np.concatenate([windows(Xs[b], idx[b]) for b in train])
        ytr = np.concatenate([ys[b] for b in train]).astype('float32') / y_scale
        sw = None
        if weight:
            sw = np.concatenate([np.full(len(idx[b]), 1.0 / len(idx[b])) for b in train])
            sw = (sw / sw.mean()).astype('float32')
        model = make_model(Xtr.shape[2])
        model.compile(tf.keras.optimizers.Adam(LR), 'mse')
        t0 = time.time()
        model.fit(Xtr, ytr, sample_weight=sw, epochs=EPOCHS, batch_size=BATCH, shuffle=True, verbose=0)
        post, full = np.arange(fpt[test], L[test]), np.arange(L[test])
        pred = model.predict(windows(Xs[test], post), verbose=0, batch_size=512).ravel() * y_scale
        rec = {'post_pred': np.clip(pred, 0, None).tolist(), 'post_true': (L[test] - 1 - post).tolist(),
               'n_train': int(len(ytr))}
        if mode == 'max50':
            fp = model.predict(windows(Xs[test], full), verbose=0, batch_size=512).ravel() * y_scale
            rec['full_pred'] = np.clip(fp, 0, None).tolist()
            rec['full_true'] = (L[test] - 1 - full).tolist()
        out[test] = rec
        mae = np.abs(np.array(rec['post_pred']) - np.array(rec['post_true'])).mean() * INTERVAL_MIN
        print(mode, seed, test, len(ytr), f'{time.time() - t0:.0f}s', f'MAE {mae:.1f}min', flush=True)
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    var = ('_scale' if scale else '') + ('_w' if weight else '')
    with open(OUT_PATH / f'{mode}{var}_s{seed}.json', 'w') as f:
        json.dump(out, f)


if __name__ == '__main__':
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    run(sys.argv[1], int(sys.argv[2]),
        scale=os.environ.get('SCALE') == '1', weight=os.environ.get('WEIGHT') == '1')
