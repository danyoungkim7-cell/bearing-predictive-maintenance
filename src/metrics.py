"""평가 지표. 오차는 모두 분 단위."""
import numpy as np

from .config import INTERVAL_MIN


def mae_min(pred, y):
    return float(np.abs(np.asarray(pred) - np.asarray(y)).mean() * INTERVAL_MIN)


def bias_min(pred, y):
    """+ = 남은 수명을 길게(위험하게), − = 짧게(보수적으로) 예측."""
    return float(((np.asarray(pred) - np.asarray(y)) * INTERVAL_MIN).mean())


def over_rate(pred, y, minutes=10):
    """실제보다 minutes분 이상 길게 예측한 시점의 비율."""
    return float((((np.asarray(pred) - np.asarray(y)) * INTERVAL_MIN) > minutes).mean())


def drop_ratio(pred, elapsed, min_len=30):
    """예측 RUL의 감소 기울기 ÷ 실제 기울기(−1). 1 = 실제만큼 감소, 0 = 정체."""
    if len(elapsed) < min_len:
        return np.nan
    return float(-np.polyfit(elapsed, pred, 1)[0])


def lead_time_min(life, fpt):
    return np.nan if fpt is None else (life - 1 - fpt) * INTERVAL_MIN


def phm2012_error(act_rul, pred_rul):
    """PHM 2012 백분율 오차. + = 이른 예측(실제보다 짧게), − = 늦은 예측(실제보다 길게)."""
    return 100.0 * (act_rul - pred_rul) / act_rul


def phm2012_accuracy(er):
    """PHM 2012 베어링별 점수. 늦은 예측(Er ≤ 0)을 이른 예측보다 4배 강하게 감점한다."""
    er = np.asarray(er, dtype=float)
    return np.where(er <= 0, np.exp(-np.log(0.5) * er / 5), np.exp(np.log(0.5) * er / 20))


def phm2012_score(act_rul, pred_rul):
    """테스트 베어링 점수의 평균 (1이 만점)."""
    return float(np.mean(phm2012_accuracy(phm2012_error(np.asarray(act_rul, float), np.asarray(pred_rul, float)))))


def bearing_and_sample_mean(values, counts):
    """베어링 평균(베어링마다 같은 비중)과 샘플 평균(경보 후 시점마다 같은 비중)."""
    v, n = np.asarray(values, float), np.asarray(counts, float)
    return float(v.mean()), float((v * n).sum() / n.sum())
