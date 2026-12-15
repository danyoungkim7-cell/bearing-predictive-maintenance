"""실시간 추론용 진동 신호 전처리."""
import numpy as np
import pandas as pd

HIST_BINS = 200
HIST_RANGE = (-20, 20)
SIGNAL_LENGTH = 2560


def read_signal(path):
    """원본 CSV에서 수평축 진동 신호를 읽는다."""
    df = pd.read_csv(path, header=None)

    if df.shape[1] == 1:
        df = pd.read_csv(path, header=None, sep=';')

    if df.shape != (SIGNAL_LENGTH, 6):
        raise ValueError(f'Invalid CSV shape: {path}')

    return df.iloc[:, 4].to_numpy(dtype=np.float64)


def make_histogram(signal):
    hist, _ = np.histogram(
        np.clip(signal, *HIST_RANGE),
        bins=HIST_BINS,
        range=HIST_RANGE
    )

    return hist / hist.max()


def make_fft(signal):
    n = len(signal)
    fft_values = np.fft.fft(signal)

    return np.abs(fft_values[:n//2])


def minmax_normalize(x):
    x_min = x.min()
    x_max = x.max()

    if x_max == x_min:
        return np.zeros_like(x)

    return 2 * (x - x_min) / (x_max - x_min) - 1


def preprocess_signal(signal):
    """측정 1회분을 SAE와 GBM용 전처리 데이터로 변환."""
    signal = np.asarray(signal, dtype=np.float64)

    if signal.shape != (SIGNAL_LENGTH,):
        raise ValueError('Signal must contain 2560 values')

    if not np.isfinite(signal).all():
        raise ValueError('Signal contains invalid values')

    hist = make_histogram(signal)
    fft = minmax_normalize(make_fft(signal))

    return hist.astype(np.float32), fft.astype(np.float32)
