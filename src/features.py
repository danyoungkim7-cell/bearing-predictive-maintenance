"""진동 특징 추출과 베어링별 정상 기준 정규화.

npz 히스토그램은 수평축 진동을 -20g~20g 고정 범위 200bin으로 센 것이라 진폭 정보가 남아 있다.
FFT는 샘플마다 Min-Max 정규화되어 절대 크기가 없으므로 스펙트럼 모양만 쓴다.
"""
import numpy as np
import pandas as pd

from .config import SR_PATH, BASE_START, BASE_END

CENTERS = (np.linspace(-20, 20, 201)[:-1] + np.linspace(-20, 20, 201)[1:]) / 2
BIN_W = 0.2
FEATS = ['rms', 'kurtosis', 'peak', 'crest', 'centroid'] + [f'band{k}' for k in range(8)]


def load_npz(bearing, path=SR_PATH):
    with np.load(path / f'{bearing}.npz') as d:
        return d['histogram'].astype(np.float32), d['fft'].astype(np.float32)


def extract_features(bearing, path=SR_PATH):
    """측정마다 RMS, Kurtosis, Peak, Crest Factor, 스펙트럼 무게중심, 8개 대역 비율 (13개)."""
    hist, fft = load_npz(bearing, path)
    return features_from_arrays(hist, fft)


def features_from_arrays(hist, fft):
    """Histogram과 FFT 배열에서 직접 13개 특징을 추출한다."""
    h, f = hist.astype(np.float64), fft.astype(np.float64)
    w = h / h.sum(1, keepdims=True)
    mean = (w * CENTERS).sum(1)
    dev = CENTERS[None, :] - mean[:, None]
    var = np.clip((w * dev**2).sum(1) - BIN_W**2 / 12, 1e-6, None)    # Sheppard 보정
    rms = np.sqrt(var + mean**2)
    kurt = (w * dev**4).sum(1) / var**2
    peak = np.array([np.abs(CENTERS[row > 0]).max() for row in h])

    s = (f + 1) / 2
    s = s / np.clip(s.sum(1, keepdims=True), 1e-12, None)
    centroid = (s * np.arange(s.shape[1])).sum(1) / s.shape[1]
    bands = s.reshape(len(s), 8, -1).sum(2)

    df = pd.DataFrame({'rms': rms, 'kurtosis': kurt, 'peak': peak, 'crest': peak / rms, 'centroid': centroid})
    for k in range(8):
        df[f'band{k}'] = bands[:, k]
    return df


def normalize_by_own_baseline(df, feats=FEATS):
    """각 베어링 자신의 정상 기준 구간(10~109번째)으로 정규화. RMS·Peak는 log 비율, 나머지는 z-score.
    운전 조건이 달라도 '정상 대비 얼마나 변했는가'로 비교할 수 있다. 미래 데이터를 쓰지 않는다."""
    ref = df[feats].iloc[BASE_START:BASE_END]
    out = pd.DataFrame(index=df.index)
    for c in feats:
        if c in ('rms', 'peak'):
            out[c] = np.log(df[c] / ref[c].median())
        else:
            out[c] = (df[c] - ref[c].median()) / (ref[c].std() + 1e-9)
    return out
