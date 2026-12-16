"""전처리, 실시간 AI 추론 및 API 통합 테스트."""

import numpy as np
import pytest

from src.config import (
    ROOT, BEARINGS, raw_dir, SR_PATH, INTERVAL_MIN
)
from src.preprocessing import read_signal, preprocess_signal
from src.features import (
    load_npz, extract_features,
    normalize_by_own_baseline
)
from src.alarm import detect_fpt_rms, detect_surge, raw_hi, smooth_hi
from src.rul import build_post_features, predict_gbm


def require_data(bearing):
    files = sorted(
        raw_dir(bearing).glob('acc_*.csv')
    )

    if not files or not (SR_PATH / f'{bearing}.npz').exists():
        pytest.skip(f'{bearing}: local dataset unavailable')

    return files


@pytest.fixture(scope='module')
def api_client():

    model_dir = ROOT / 'checkpoints' / 'final'

    for name in ['final_rul_gbm.joblib', 'final_sae.pt']:
        if not (model_dir / name).exists():
            pytest.skip(f'Model unavailable: {name}')

    from fastapi.testclient import TestClient
    from src.api import app

    with TestClient(app) as client:
        yield client


# 1. 원본 신호와 학습용 전처리 일치 검증
@pytest.mark.parametrize('bearing', BEARINGS)
def test_preprocessing_parity(bearing):

    files = require_data(bearing)
    old_hist, old_fft = load_npz(bearing)

    assert len(files) == len(old_hist) == len(old_fft)

    for i in [0, len(files)//2, len(files)-1]:

        hist, fft = preprocess_signal(
            read_signal(files[i])
        )

        np.testing.assert_array_equal(hist, old_hist[i])
        np.testing.assert_array_equal(fft, old_fft[i])


# 2. API 기본 기능
def test_api_health(api_client):

    response = api_client.get('/health')
    assert response.status_code == 200
    assert response.json()['gbm_loaded']
    assert response.json()['sae_loaded']

    response = api_client.get('/bearings')
    assert response.status_code == 200
    assert response.json()['bearings'] == BEARINGS

    response = api_client.post(
        '/sessions',
        json={'bearing_id': 'InvalidBearing'}
    )
    assert response.status_code == 400


# 3. 설비별 세션 독립성
def test_session_isolation(api_client):

    require_data('Bearing1_1')
    require_data('Bearing2_7')

    ids = []

    try:
        for b in ['Bearing1_1', 'Bearing2_7']:

            response = api_client.post(
                '/sessions',
                json={'bearing_id': b}
            )
            assert response.status_code == 200
            ids.append(response.json()['session_id'])

        assert ids[0] != ids[1]

        r1 = api_client.post(
            f'/sessions/{ids[0]}/step',
            params={'count': 5}
        )
        r2 = api_client.post(
            f'/sessions/{ids[1]}/step',
            params={'count': 2}
        )

        assert r1.status_code == 200
        assert r2.status_code == 200

        assert [
            x['index'] for x in r1.json()['measurements']
        ] == list(range(5))

        assert [
            x['index'] for x in r2.json()['measurements']
        ] == list(range(2))

        response = api_client.post(
            f'/sessions/{ids[0]}/step'
        )

        assert response.status_code == 200
        assert response.json()['measurements'][0]['index'] == 5

    finally:
        for sid in ids:
            assert api_client.delete(
                f'/sessions/{sid}'
            ).status_code == 200

            assert api_client.post(
                f'/sessions/{sid}/step'
            ).status_code == 404


# 4. 원본 CSV → API → AI 추론 전체 검증
@pytest.mark.parametrize(
    'bearing',
    ['Bearing1_1', 'Bearing2_7']
)
def test_end_to_end(api_client, bearing):

    files = require_data(bearing)

    from src.api import engine

    df = extract_features(bearing)
    hist, _ = load_npz(bearing)

    fpt = detect_fpt_rms(df['rms'])

    expected_hi = smooth_hi(
        raw_hi(engine.sae, hist)
    )

    expected_rul = np.full(len(df), np.nan)

    if fpt is not None:
        norm = normalize_by_own_baseline(df)
        X, _, _ = build_post_features(norm, fpt)

        expected_rul[fpt:] = (
            predict_gbm(engine.gbm, X) * INTERVAL_MIN
        )

    response = api_client.post(
        '/sessions',
        json={'bearing_id': bearing}
    )

    assert response.status_code == 200
    sid = response.json()['session_id']

    states = []

    try:
        finished = False

        for _ in range(len(files)//100 + 2):

            response = api_client.post(
                f'/sessions/{sid}/step',
                params={'count': 100}
            )

            assert response.status_code == 200

            result = response.json()
            states.extend(result['measurements'])

            if result['finished']:
                finished = True
                break

        assert finished
        assert len(states) == len(files) == len(df)

        assert [
            s['index'] for s in states
        ] == list(range(len(df)))

        assert states[-1]['fpt'] == fpt

        np.testing.assert_allclose(
            [s['rms'] for s in states],
            df['rms'].to_numpy(),
            atol=1e-9,
            rtol=1e-9
        )

        np.testing.assert_allclose(
            np.array([s['hi'] for s in states], dtype=float),
            expected_hi,
            atol=1e-8,
            rtol=1e-4,
            equal_nan=True
        )

        np.testing.assert_allclose(
            np.array([s['rul_min'] for s in states], dtype=float),
            expected_rul,
            atol=1e-8,
            rtol=1e-8,
            equal_nan=True
        )

        if fpt is None:
            assert all(not s['alarm'] for s in states)
            assert all(s['rul_min'] is None for s in states)
        else:
            assert all(
                s['rul_min'] is None for s in states[:fpt]
            )
            assert all(
                s['alarm'] for s in states[fpt:]
            )

        # 급등 감지(표시 전용)도 배치 규칙과 같은 시점
        assert states[-1]['surge_index'] == detect_surge(df['rms'])

        # 재생 기준 실제 RUL: 마지막 측정 = 0
        np.testing.assert_allclose(
            [s['true_rul_min'] for s in states],
            (len(df) - 1 - np.arange(len(df))) * INTERVAL_MIN
        )

    finally:
        api_client.delete(f'/sessions/{sid}')


# 5. LOBO 검증 모드: 시연 설비를 뺀 모델로 추론하고, 배치 LOBO 예측과 일치
def test_lobo_mode_end_to_end(api_client):

    from src.api import engine

    if not engine.lobo_models:
        pytest.skip('LOBO models unavailable')

    bearing = 'Bearing1_1'
    files = require_data(bearing)

    df = extract_features(bearing)
    fpt = detect_fpt_rms(df['rms'])
    X, _, _ = build_post_features(normalize_by_own_baseline(df), fpt)

    expected = np.full(len(df), np.nan)
    expected[fpt:] = (
        predict_gbm(engine.lobo_models[bearing], X) * INTERVAL_MIN
    )

    response = api_client.post(
        '/sessions',
        json={'bearing_id': bearing, 'model_mode': 'lobo'}
    )
    assert response.status_code == 200
    assert response.json()['model_mode'] == 'lobo'
    sid = response.json()['session_id']

    try:
        states = []
        for _ in range(len(files)//100 + 2):
            result = api_client.post(
                f'/sessions/{sid}/step',
                params={'count': 100}
            ).json()
            states.extend(result['measurements'])
            if result['finished']:
                break

        assert len(states) == len(df)

        np.testing.assert_allclose(
            np.array([s['rul_min'] for s in states], dtype=float),
            expected,
            atol=1e-8,
            rtol=1e-8,
            equal_nan=True
        )

        # 배포 모델과는 다른 예측 (시연 설비를 학습에 쓰지 않았기 때문)
        deploy = predict_gbm(engine.gbm, X) * INTERVAL_MIN
        assert not np.allclose(expected[fpt:], deploy)

    finally:
        api_client.delete(f'/sessions/{sid}')


def test_lobo_mode_rejects_unknown_mode(api_client):

    response = api_client.post(
        '/sessions',
        json={'bearing_id': 'Bearing1_1', 'model_mode': 'other'}
    )
    assert response.status_code == 422
