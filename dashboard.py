import streamlit as st
import httpx
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    CONDITION, INTERVAL_MIN,
    BASE_END, RMS_THRESHOLD, RMS_PERSIST
)

API = 'http://127.0.0.1:8000'

st.set_page_config(
    page_title='Bearing Monitoring Center',
    page_icon='⚙️',
    layout='wide'
)


def request(method, path, **kwargs):
    response = httpx.request(
        method,
        API + path,
        timeout=60,
        **kwargs
    )
    response.raise_for_status()
    return response.json()


try:
    health = request('GET', '/health')
    bearings = request('GET', '/bearings')['bearings']
except httpx.HTTPError:
    st.error('FastAPI 서버에 연결할 수 없습니다.')
    st.stop()


# ==============================
# 1. 세션 관리
# ==============================

defaults = {
    'session_id': None,
    'bearing_id': None,
    'history': [],
    'running': False,
    'finished': False,
    'invalid': False,
    'step_pending': False,
    'error_msg': None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

s = st.session_state


def start_session(bearing):

    s.running = False
    s.finished = False
    s.history = []
    s.step_pending = False
    s.invalid = False
    s.error_msg = None
    s.bearing_id = bearing

    try:
        if s.session_id:
            response = httpx.delete(
                API + f'/sessions/{s.session_id}',
                timeout=60
            )
            if response.status_code != 404:
                response.raise_for_status()

        s.session_id = None

        result = request(
            'POST',
            '/sessions',
            json={'bearing_id': bearing}
        )

        s.session_id = result['session_id']

    except httpx.HTTPError as e:
        s.invalid = True
        s.error_msg = str(e)


# ==============================
# 2. 사이드바 제어 패널
# ==============================

with st.sidebar:

    st.title('⚙️ CONTROL CENTER')
    st.caption('SMART FACTORY · PHM SYSTEM')

    st.divider()

    bearing = st.selectbox(
        '모니터링 설비',
        bearings
    )

    condition = int(
        bearing.split('_')[0].replace('Bearing', '')
    )

    rpm, load = CONDITION[condition].split(' / ')

    st.subheader('설비 운전 정보')

    c1, c2 = st.columns(2)
    c1.metric('회전속도', rpm.replace('rpm', ''))
    c2.metric('하중', load)

    st.caption(f'Operating Condition {condition}')
    st.caption('Sampling Rate: 25.6 kHz')
    st.caption('Measurement Interval: 10 sec')

    st.divider()

    speed = st.select_slider(
        '데이터 재생 속도',
        options=[1, 10, 25, 50, 100],
        value=100
    )

    # 설비 변경 시 자동으로 세션 전환
    if s.bearing_id != bearing:
        start_session(bearing)

    if st.button(
        '↻ 세션 초기화',
        use_container_width=True
    ):
        start_session(bearing)

    ready = bool(
        s.session_id
        and not s.finished
        and not s.invalid
    )

    if st.button(
        '▶ 자동 재생',
        use_container_width=True,
        disabled=not ready or s.running
    ):
        s.running = True

    if st.button(
        'Ⅱ 일시정지',
        use_container_width=True
    ):
        s.running = False

    if st.button(
        '다음 측정',
        use_container_width=True,
        disabled=not ready or s.running
    ):
        s.step_pending = True

    st.divider()

    st.subheader('AI SYSTEM')

    st.write('🟢 FastAPI Connected')
    st.write('🟢 SAE Model Loaded'
             if health['sae_loaded'] else 'SAE Error')
    st.write('🟢 GBM Model Loaded'
             if health['gbm_loaded'] else 'GBM Error')

    st.caption('Data Source: FEMTO-ST')
    st.caption('Mode: Accelerated Sensor Replay')


# ==============================
# 3. 메인 화면
# ==============================

st.caption('MANUFACTURING AI / ASSET INTELLIGENCE')

st.title('Predictive Maintenance Center')

st.caption(
    '실시간 설비 상태 감시 · 이상 경보 · 잔여수명 추론'
)

st.info(
    '과거 센서 데이터 재생 기반 프로토타입 | '
    '배포 모델 학습에 사용된 데이터가 포함된 시연 환경'
)


@st.fragment(
    run_every=1.0 if s.running else None
)
def dashboard():

    # --------------------------
    # 실시간 API 추론
    # --------------------------

    if (
        s.session_id
        and not s.finished
        and not s.invalid
        and (s.running or s.step_pending)
    ):

        try:
            result = request(
                'POST',
                f'/sessions/{s.session_id}/step',
                params={
                    'count': speed if s.running else 1
                }
            )

            s.history.extend(result['measurements'])
            s.finished = result['finished']
            s.step_pending = False

            if s.finished:
                s.running = False
                st.rerun()

        except httpx.HTTPError as e:
            s.running = False
            s.step_pending = False
            s.invalid = True
            s.error_msg = str(e)
            st.rerun()

    if s.error_msg:
        st.error(
            f'API 오류: {s.error_msg}. '
            '세션을 초기화하세요.'
        )

    st.subheader(f'ASSET / {s.bearing_id}')

    if not s.history:
        st.info('자동 재생 또는 다음 측정을 눌러 시작하세요.')
        return

    df = pd.DataFrame(s.history)
    latest = s.history[-1]

    # --------------------------
    # 상태 판단
    # --------------------------

    if s.finished and not latest['alarm']:
        status = '경보 없이 종료'

    elif latest['alarm']:
        status = '이상 경보'

    elif latest['status'] == 'warming_up':
        status = '기준 수집'

    elif (
        latest['rms_ratio'] is not None
        and latest['rms_ratio'] > RMS_THRESHOLD
    ):
        status = '임계값 초과'

    else:
        status = '경보 미발생'

    if s.finished:
        st.caption('REPLAY COMPLETED')
    elif s.running:
        st.caption('● LIVE SENSOR REPLAY')
    else:
        st.caption('Ⅱ REPLAY PAUSED')

    # --------------------------
    # 핵심 상태 카드
    # --------------------------

    cols = st.columns(5)

    metrics = [
        (
            'OPERATING TIME',
            f"{latest['age_min']:.1f} min"
        ),
        (
            'VIBRATION RMS',
            f"{latest['rms']:.3f} g"
        ),
        (
            'HEALTH INDICATOR',
            f"{latest['hi']:.6f}"
            if latest['hi'] is not None else '—'
        ),
        (
            'PREDICTED RUL',
            f"{latest['rul_min']:.1f} min"
            if latest['rul_min'] is not None else 'N/A'
        ),
        (
            'ASSET STATUS',
            status
        )
    ]

    for col, (label, value) in zip(cols, metrics):
        with col:
            with st.container(border=True):
                st.metric(label, value)

    # --------------------------
    # 경보 및 예측 안내
    # --------------------------

    if latest['alarm']:

        fpt_min = latest['fpt'] * INTERVAL_MIN

        st.error(
            f'⚠ RMS 이상 경보 발생 | '
            f'FPT: {fpt_min:.2f}분 | '
            'GBM 잔여수명 추론 활성화'
        )

    elif s.finished:

        st.warning(
            '기록 종료까지 RMS 경보가 발생하지 않았습니다. '
            '급격한 열화 또는 미탐지 가능성이 있으며 '
            '정상 상태를 보장하지 않습니다. RUL 예측 불가.'
        )

    elif latest['status'] == 'warming_up':

        st.info('초기 정상 추정 기준 수집 중 · RUL 예측 대기')

    elif status == '임계값 초과':

        st.warning(
            f'RMS 임계값 초과 · '
            f'{RMS_PERSIST}회 연속 초과 조건 미확정'
        )

    else:

        st.info(
            '상태 감시 중 · RMS 경보 미발생 · '
            'RUL 예측 대기'
        )

    # --------------------------
    # 실시간 차트
    # --------------------------

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            '01 / Vibration RMS',
            '02 / Normalized RMS Ratio',
            '03 / SAE Health Indicator',
            '04 / Remaining Useful Life'
        ],
        vertical_spacing=0.15,
        horizontal_spacing=0.08
    )

    charts = [
        ('rms', 1, 1, '#38BDF8', 'g'),
        ('rms_ratio', 1, 2, '#818CF8', 'Ratio'),
        ('hi', 2, 1, '#2DD4BF', 'HI'),
        ('rul_min', 2, 2, '#FBBF24', 'min')
    ]

    for column, row, col, color, unit in charts:

        fig.add_trace(
            go.Scatter(
                x=df['age_min'],
                y=df[column],
                mode='lines',
                line=dict(
                    color=color,
                    width=2
                ),
                connectgaps=False,
                name=column
            ),
            row=row,
            col=col
        )

        fig.update_yaxes(
            title_text=unit,
            row=row,
            col=col
        )

    fig.add_hline(
        y=RMS_THRESHOLD,
        line_dash='dash',
        line_color='#F87171',
        annotation_text='Threshold',
        row=1,
        col=2
    )

    if latest['fpt'] is not None:

        fig.add_vline(
            x=latest['fpt'] * INTERVAL_MIN,
            line_dash='dash',
            line_color='#F87171',
            line_width=1.5
        )

    if latest['rul_min'] is None:

        fig.add_annotation(
            x=0.5,
            y=0.5,
            xref='x4 domain',
            yref='y4 domain',
            text='RUL NOT AVAILABLE',
            showarrow=False,
            font=dict(
                size=14,
                color='#94A3B8'
            )
        )

    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='#111827',
        plot_bgcolor='#111827',
        font=dict(color='#CBD5E1'),
        height=620,
        showlegend=False,
        margin=dict(l=40, r=30, t=60, b=40)
    )

    fig.update_xaxes(
        title_text='Operating Time (min)',
        gridcolor='#263244'
    )

    fig.update_yaxes(
        gridcolor='#263244'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------
    # 이벤트 이력
    # --------------------------

    left, right = st.columns([1, 1])

    with left:

        st.subheader('EVENT LOG')

        events = [{
            '시간(min)': 0,
            '이벤트': '센서 데이터 수신 시작'
        }]

        if latest['index'] >= BASE_END - 1:

            events.append({
                '시간(min)':
                    round((BASE_END - 1) * INTERVAL_MIN, 2),
                '이벤트': '정상 추정 기준 수집 완료'
            })

        if latest['fpt'] is not None:

            events.append({
                '시간(min)':
                    round(latest['fpt'] * INTERVAL_MIN, 2),
                '이벤트': 'RMS 경보 확정 · RUL 추론 시작'
            })

        if s.finished:

            events.append({
                '시간(min)': round(latest['age_min'], 2),
                '이벤트':
                    '기록 종료'
                    if latest['alarm']
                    else '기록 종료 · 경보 미발생'
            })

        st.dataframe(
            pd.DataFrame(events),
            hide_index=True,
            use_container_width=True
        )

    with right:

        st.subheader('AI INFERENCE STATUS')

        st.write('**SAE** | 비지도 정상 패턴 학습')
        st.write('**RMS** | 지속 조건 기반 이상 경보')
        st.write('**GBM** | 경보 이후 잔여수명 회귀')

        st.caption(
            f'Processed Measurements: {len(df):,}'
        )

    with st.expander('최근 센서 및 AI 추론 데이터'):

        st.dataframe(
            df.tail(20),
            use_container_width=True
        )

    st.divider()

    st.caption(
        'SAE HI는 보조 상태 지표이며 단독 정비 경보에 '
        '사용하지 않습니다. 미탐지 및 RUL 예측 오차가 '
        '존재합니다. 실제 정비 의사결정용으로 검증된 '
        '시스템은 아닙니다.'
    )


dashboard()
