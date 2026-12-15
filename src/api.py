"""베어링 예지보전 FastAPI 서버."""

from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .config import BEARINGS
from .inference import InferenceEngine
from .simulator import replay_measurements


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


@app.get('/health')
def health():
    return {
        'status': 'ok',
        'gbm_loaded': engine.gbm is not None,
        'sae_loaded': engine.sae is not None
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

    session_id = str(uuid4())

    with lock:
        sessions[session_id] = {
            'bearing_id': bearing,
            'monitor': engine.new_monitor(),
            'stream': replay_measurements(bearing),
            'finished': False
        }

    return {
        'session_id': session_id,
        'bearing_id': bearing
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
