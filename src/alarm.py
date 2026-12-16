"""경보(FPT) 탐지.

- detect_fpt_rms   : RMS가 정상 기준의 2배를 10회 연속 넘은 시점 (배치 계산, 최종 채택 규칙)
- RmsAlarmMonitor  : 같은 규칙을 측정 1회씩 받아 판단하는 실시간 버전
- SAE·HI 유틸리티  : 13번 노트북 검증용 (사전 기준 A에서 미채택)

경보가 끝까지 울리지 않으면 None을 반환한다. 마지막 측정 시점을 FPT로 대신 쓰지 않는다.
"""
from collections import deque

import numpy as np
import pandas as pd

from .config import (BASE_START, BASE_END, RMS_THRESHOLD, RMS_SMOOTH, RMS_PERSIST,
                     SURGE_THRESHOLD, SURGE_PERSIST)


# ----------------------------------------------------------------------------- RMS 경보
def detect_fpt_rms(rms, th=RMS_THRESHOLD, smooth=RMS_SMOOTH, persist=RMS_PERSIST):
    """RMS / 정상 기준값의 이동 중앙값이 th를 persist회 연속 넘은 첫 시점. 없으면 None."""
    rms = np.asarray(rms, dtype=float)
    base = np.median(rms[BASE_START:BASE_END])
    ratio = pd.Series(rms / base).rolling(smooth, min_periods=smooth).median()
    ok = (ratio > th).astype(int).rolling(persist, min_periods=persist).min().to_numpy()
    idx = np.where(ok == 1)[0]
    idx = idx[idx >= BASE_END]
    return int(idx[0]) if len(idx) else None


class RmsAlarmMonitor:
    """detect_fpt_rms와 같은 규칙을 실시간으로 적용한다.

    >>> mon = RmsAlarmMonitor()
    >>> for rms in stream:
    ...     state = mon.update(rms)      # {'index', 'ratio', 'alarm', 'fpt'}
    """

    def __init__(self, th=RMS_THRESHOLD, smooth=RMS_SMOOTH, persist=RMS_PERSIST):
        self.th, self.smooth, self.persist = th, smooth, persist
        self.history = []
        self.base = None
        self.flags = deque(maxlen=persist)
        self.fpt = None

    @property
    def index(self):
        return len(self.history) - 1

    def _ratio_at(self, t):
        w = self.history[t - self.smooth + 1:t + 1]
        return float(np.median(w) / self.base)

    def update(self, rms):
        self.history.append(float(rms))
        i = self.index
        ratio = None
        if i == BASE_END - 1:
            # 정상 기준 구간이 다 모인 순간 기준값을 확정하고, 직전 persist개 시점의 초과 여부를 채운다.
            # (배치 규칙과 같은 결과를 내기 위해서이며, 이 시점까지의 데이터만 사용한다)
            self.base = float(np.median(self.history[BASE_START:BASE_END]))
            for t in range(BASE_END - self.persist, BASE_END):
                self.flags.append(self._ratio_at(t) > self.th)
            ratio = self._ratio_at(i)
        elif i >= BASE_END:
            ratio = self._ratio_at(i)
            self.flags.append(ratio > self.th)
            if self.fpt is None and len(self.flags) == self.persist and all(self.flags):
                self.fpt = i
        return {'index': i, 'ratio': ratio, 'alarm': self.fpt is not None, 'fpt': self.fpt}


# ----------------------------------------------------------------------------- 급등 감지 (표시 전용)
def detect_surge(rms, th=SURGE_THRESHOLD, persist=SURGE_PERSIST):
    """순간 RMS / 정상 기준값이 th 이상을 persist회 연속 기록한 첫 시점. 없으면 None.

    지속 조건 경보(detect_fpt_rms)를 대신하지 않는다. 대시보드 상태 표시에만 쓴다.
    """
    rms = np.asarray(rms, dtype=float)
    ratio = rms / np.median(rms[BASE_START:BASE_END])
    run = 0
    for i in range(BASE_END, len(rms)):
        run = run + 1 if ratio[i] >= th else 0
        if run >= persist:
            return i
    return None


class SurgeMonitor:
    """detect_surge와 같은 규칙의 실시간 버전. 정상 기준값은 RmsAlarmMonitor와 공유한다."""

    def __init__(self, th=SURGE_THRESHOLD, persist=SURGE_PERSIST):
        self.th, self.persist = th, persist
        self.run = 0
        self.index = None

    def update(self, i, rms, base):
        """i: 측정 인덱스, base: 정상 기준값(기준 구간 이전에는 None)."""
        ratio = None if base is None else float(rms / base)
        if i >= BASE_END:
            self.run = self.run + 1 if ratio >= self.th else 0
            if self.index is None and self.run >= self.persist:
                self.index = i
        return {'instant_ratio': ratio, 'surge': self.index is not None, 'surge_index': self.index}


# ----------------------------------------------------------------------------- SAE·HI 경보 (검증용)
def make_sae():
    """07번 노트북과 같은 Stacked Autoencoder (200→128→64→16→64→128→200)."""
    import torch.nn as nn

    class StackedAutoencoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(200, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                         nn.Linear(64, 16))
            self.decoder = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                         nn.Linear(128, 200), nn.Sigmoid())

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return StackedAutoencoder()


def train_sae(hist_by_bearing, train_bearings, seed=0, epochs=100, batch_size=32, lr=0.001):
    """07번과 같은 학습 절차. 학습 데이터는 학습 베어링들의 정상 기준 구간(10~109번째)만."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed)
    np.random.seed(seed)
    X = torch.tensor(np.vstack([hist_by_bearing[b][BASE_START:BASE_END] for b in train_bearings]))
    loader = DataLoader(TensorDataset(X, X), batch_size=batch_size, shuffle=True)
    sae = make_sae()
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        sae.train()
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(sae(x), y)
            loss.backward()
            opt.step()
    sae.eval()
    return sae


def raw_hi(sae, hist):
    """측정별 재구성 MSE."""
    import torch
    with torch.no_grad():
        x = torch.tensor(hist)
        return ((sae(x) - x) ** 2).mean(1).numpy()


def smooth_hi(hi, window=20):
    """과거 window개 이동평균 (causal). 길들이기 구간(0~9번째)은 제외한다."""
    s = pd.Series(np.where(np.arange(len(hi)) < BASE_START, np.nan, hi))
    return s.rolling(window, min_periods=1).mean().to_numpy()


def baseline_stats(s):
    """정상 기준 구간의 중앙값과 보정 MAD (하한: 중앙값의 0.1%)."""
    ref = s[BASE_START:BASE_END]
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    return med, max(mad, 1e-3 * abs(med), 1e-12)


def confirm_alarm(s, thr, start=BASE_END, persist=10):
    """start 이후 thr를 persist회 연속 넘어 경보가 확정된 시점. 없으면 None."""
    run = 0
    for i in range(start, len(s)):
        run = run + 1 if s[i] > thr else 0
        if run >= persist:
            return i
    return None


def alarm_at_k(s, k, persist=10):
    med, mad = baseline_stats(s)
    thr = med + k * mad
    return confirm_alarm(s, thr, persist=persist), thr
