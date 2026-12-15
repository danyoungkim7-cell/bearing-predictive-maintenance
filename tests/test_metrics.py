import numpy as np

from src.metrics import phm2012_accuracy, phm2012_error, phm2012_score


def test_phm2012_accuracy_anchor_points():
    # 정확하면 1, 20% 이르게 예측하면 0.5, 5% 늦게 예측하면 0.5
    assert np.isclose(phm2012_accuracy(0.0), 1.0)
    assert np.isclose(phm2012_accuracy(20.0), 0.5)
    assert np.isclose(phm2012_accuracy(-5.0), 0.5)


def test_phm2012_error_sign():
    assert phm2012_error(100, 80) == 20.0      # 실제보다 짧게 = 이른 예측 = +
    assert phm2012_error(100, 120) == -20.0    # 실제보다 길게 = 늦은 예측 = −


def test_phm2012_score_mean():
    assert np.isclose(phm2012_score([100, 100], [100, 80]), (1.0 + 0.5) / 2)
