"""베어링 예지보전 FastAPI 서버."""

from threading import Lock
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .config import BEARINGS, INTERVAL_MIN
from .inference import InferenceEngine
from .simulator import replay_measurements, measurement_files


app = FastAPI(
    title='Bearing Predictive Maintenance API',
    description='SAE HI Monitoring & GBM RUL Prediction',
    version='1.0.0'
)

engine = InferenceEngine()

sessions = {}
lock = Lock()


class StartRequest(BaseModel):
    bearing_id: str
    model_mode: Literal['deploy', 'lobo'] = 'deploy'


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'gbm_loaded': engine.gbm is not None,
        'sae_loaded': engine.sae is not None,
        'lobo_loaded': bool(engine.lobo_models)
    }


@app.get('/bearings')
def get_bearings():
    return {'bearings': BEARINGS}


@app.post('/sessions')
def start_session(request: StartRequest):

    bearing = request.bearing_id

    if bearing not in BEARINGS:
        raise HTTPException(
            status_code=400,
            detail='Unknown bearing'
        )

    try:
        _, model_label = engine.select_gbm(
            bearing, request.model_mode
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    session_id = str(uuid4())

    with lock:
        sessions[session_id] = {
            'bearing_id': bearing,
            'monitor': engine.new_monitor(
                bearing, request.model_mode
            ),
            'stream': replay_measurements(bearing),
            'n_total': len(measurement_files(bearing)),
            'finished': False
        }

    return {
        'session_id': session_id,
        'bearing_id': bearing,
        'model_mode': request.model_mode,
        'model_label': model_label
    }


@app.post('/sessions/{session_id}/step')
def step(
    session_id: str,
    count: int = Query(1, ge=1, le=100)
):

    with lock:

        if session_id not in sessions:
            raise HTTPException(
                status_code=404,
                detail='Session not found'
            )

        session = sessions[session_id]
        results = []

        for _ in range(count):

            if session['finished']:
                break

            try:
                sample = next(session['stream'])
            except StopIteration:
                session['finished'] = True
                break

            state = session['monitor'].update(
                sample['signal']
            )

            # 재생 데이터에서만 알 수 있는 정답 (기록 종료까지 남은 시간).
            # 모델 입력에는 쓰지 않고, 시연 화면에서 예측과 비교하는 용도다.
            state['true_rul_min'] = (
                session['n_total'] - 1 - state['index']
            ) * INTERVAL_MIN

            results.append(state)

        return {
            'bearing_id': session['bearing_id'],
            'finished': session['finished'],
            'count': len(results),
            'measurements': results
        }


@app.delete('/sessions/{session_id}')
def delete_session(session_id: str):

    with lock:
        if session_id not in sessions:
            raise HTTPException(
                status_code=404,
                detail='Session not found'
            )

        del sessions[session_id]

    return {'status': 'deleted'}
