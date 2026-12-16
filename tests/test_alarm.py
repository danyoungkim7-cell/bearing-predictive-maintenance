"""실행: 프로젝트 루트에서 `python -m pytest tests`"""
import numpy as np
import pytest

from src.alarm import detect_fpt_rms, RmsAlarmMonitor, detect_surge, SurgeMonitor
from src.config import BEARINGS, SR_PATH


def run_monitor(rms):
    mon = RmsAlarmMonitor()
    for v in rms:
        state = mon.update(v)
    return state['fpt']


def test_no_alarm_returns_none():
    rms = np.ones(500)                       # 진동이 끝까지 변하지 않음
    assert detect_fpt_rms(rms) is None       # 마지막 시점을 FPT로 만들지 않는다
    assert run_monitor(rms) is None


def test_step_change_detected_after_persist():
    rms = np.r_[np.ones(300), 3 * np.ones(100)]
    fpt = detect_fpt_rms(rms)
    assert fpt is not None and 300 <= fpt < 320
    assert run_monitor(rms) == fpt


def test_alarm_never_before_baseline_window():
    rms = 3 * np.ones(300)                   # 처음부터 높아도 기준 구간(10~109) 이후에만 판단
    assert detect_fpt_rms(rms) is None


@pytest.mark.skipif(not SR_PATH.exists(), reason='data/processed/sr_oiada 없음')
@pytest.mark.parametrize('bearing', BEARINGS)
def test_monitor_matches_batch_on_real_data(bearing):
    from src.features import extract_features
    rms = extract_features(bearing).rms.to_numpy()
    assert run_monitor(rms) == detect_fpt_rms(rms)


# ----------------------------------------------------------------------------- 급등 감지 (표시 전용)
def run_surge(rms):
    alarm, surge = RmsAlarmMonitor(), SurgeMonitor()
    for i, v in enumerate(rms):
        alarm.update(v)
        state = surge.update(i, v, alarm.base)
    return state['surge_index']


def test_surge_detects_sudden_jump_that_persistence_rule_misses():
    rms = np.r_[np.ones(300), 18 * np.ones(3)]   # 기록 끝에서 급등 (Bearing2_7 형태)
    assert detect_fpt_rms(rms) is None             # 지속 조건 경보는 확정되지 않음
    assert detect_surge(rms) == 301                # 2회 연속 초과 시점
    assert run_surge(rms) == 301


def test_surge_ignores_single_spike():
    rms = np.ones(400)
    rms[250] = 10                                  # 한 번 튀는 값은 무시
    assert detect_surge(rms) is None
    assert run_surge(rms) is None


@pytest.mark.skipif(not SR_PATH.exists(), reason='data/processed/sr_oiada 없음')
@pytest.mark.parametrize('bearing', BEARINGS)
def test_surge_monitor_matches_batch_and_never_fires_before_alarm(bearing):
    from src.features import extract_features
    rms = extract_features(bearing).rms.to_numpy()
    surge, fpt = detect_surge(rms), detect_fpt_rms(rms)
    assert run_surge(rms) == surge
    if fpt is not None:
        assert surge is None or surge >= fpt       # 경보 베어링에서는 경보보다 먼저 울리지 않음
