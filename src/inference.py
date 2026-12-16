"""실시간 베어링 상태 모니터링 및 RUL 추론 엔진."""

from collections import deque

import numpy as np
import pandas as pd
import joblib
import torch

from .config import (
    ROOT, BASE_START, BASE_END, INTERVAL_MIN
)

from .preprocessing import preprocess_signal

from .features import (
    FEATS, features_from_arrays,
    normalize_by_own_baseline
)

from .alarm import (
    RmsAlarmMonitor, SurgeMonitor, make_sae, raw_hi
)

from .rul import predict_gbm


MODEL_MODES = ('deploy', 'lobo')


class InferenceEngine:
    """배포용 AI 모델을 불러오고 베어링별 모니터를 생성한다.

    model_mode
    - 'deploy': 경보가 울린 12개 베어링 전체로 학습한 배포 모델
    - 'lobo'  : 시연 설비를 학습에서 뺀 모델 (Leave-One-Bearing-Out). 재생 데이터로
                시연할 때 학습에 쓴 데이터를 다시 맞히는 것처럼 보이지 않게 한다.
    """

    def __init__(self):

        model_dir = ROOT / 'checkpoints' / 'final'

        gbm_bundle = joblib.load(
            model_dir / 'final_rul_gbm.joblib'
        )

        self.gbm = gbm_bundle['model']
        self.training_bearings = list(
            gbm_bundle['training_bearings']
        )

        assert gbm_bundle['input_dim'] == 40
        assert gbm_bundle['features'] == FEATS

        # LOBO 시연 모델 (scripts/train_lobo_models.py). 없으면 배포 모드만 쓴다.
        self.lobo_models = {}
        lobo_path = model_dir / 'lobo_rul_gbm.joblib'

        if lobo_path.exists():
            lobo_bundle = joblib.load(lobo_path)
            assert lobo_bundle['input_dim'] == 40
            assert lobo_bundle['features'] == FEATS
            self.lobo_models = lobo_bundle['models']

        sae_bundle = torch.load(
            model_dir / 'final_sae.pt',
            map_location='cpu',
            weights_only=True
        )

        self.sae = make_sae()

        self.sae.load_state_dict(
            sae_bundle['model_state_dict']
        )

        self.sae.eval()

    def select_gbm(self, bearing=None, model_mode='deploy'):
        """설비와 모드에 맞는 GBM과 설명 문구를 돌려준다."""

        if model_mode not in MODEL_MODES:
            raise ValueError(f'Unknown model_mode: {model_mode}')

        if model_mode == 'deploy':
            return self.gbm, '배포 모델 (경보 베어링 12개 전체 학습)'

        if bearing in self.lobo_models:
            return (
                self.lobo_models[bearing],
                f'LOBO 모델 ({bearing} 제외 11개 학습)'
            )

        if bearing is not None and bearing not in self.training_bearings:
            # 경보 미탐지 베어링은 원래 RUL 학습에 쓰이지 않았다.
            return self.gbm, f'배포 모델 ({bearing}은 RUL 학습 미사용)'

        raise ValueError(
            'LOBO 모델이 없습니다. scripts/train_lobo_models.py를 실행하세요.'
        )

    def new_monitor(self, bearing=None, model_mode='deploy'):
        gbm, _ = self.select_gbm(bearing, model_mode)
        return BearingMonitor(gbm, self.sae)


class BearingMonitor:
    """베어링 하나의 실시간 상태를 관리한다."""

    def __init__(self, gbm, sae):

        self.gbm = gbm
        self.sae = sae

        self.alarm_monitor = RmsAlarmMonitor()
        self.surge_monitor = SurgeMonitor()

        self.warmup_features = []
        self.norm_history = []
        self.hi_history = deque(maxlen=20)
        self.warmup_hi = []
        self.hi_base = None

        self.baseline_median = None
        self.baseline_std = None

        self.log_indices = [
            FEATS.index('rms'),
            FEATS.index('peak')
        ]

        self.index = -1

    def update(self, signal):

        # 1. 실시간 신호 전처리
        hist, fft = preprocess_signal(signal)

        df = features_from_arrays(
            hist[None, :],
            fft[None, :]
        )

        features = df[FEATS].to_numpy()[0]

        if not np.isfinite(features).all():
            raise ValueError('Invalid features')

        self.index += 1
        i = self.index

        rms = float(df['rms'].iloc[0])

        # 2. SAE 건강 상태 지표
        hi_raw = float(
            raw_hi(self.sae, hist[None, :])[0]
        )

        hi = None

        if i >= BASE_START:
            self.hi_history.append(hi_raw)
            hi = float(np.mean(self.hi_history))

        # HI 배율: 정상 기준 구간(10~109번째) 평활 HI 중앙값 대비
        if BASE_START <= i < BASE_END:
            self.warmup_hi.append(hi)
            if i == BASE_END - 1:
                self.hi_base = float(np.median(self.warmup_hi))

        hi_ratio = (
            hi / self.hi_base
            if self.hi_base and hi is not None else None
        )

        # 3. RMS 경보 판단
        alarm_state = self.alarm_monitor.update(rms)

        # 급등 감지 (표시 전용, 경보·RUL과 무관)
        surge_state = self.surge_monitor.update(
            i, rms, self.alarm_monitor.base
        )

        # 4. 초기 정상 기준 설정
        if i < BASE_END:

            self.warmup_features.append(features)

            if i == BASE_END - 1:

                warmup_df = pd.DataFrame(
                    self.warmup_features,
                    columns=FEATS
                )

                ref = warmup_df.iloc[
                    BASE_START:BASE_END
                ]

                self.baseline_median = (
                    ref.median().to_numpy()
                )

                self.baseline_std = (
                    ref.std().to_numpy()
                )

                normalized = normalize_by_own_baseline(
                    warmup_df
                ).to_numpy()

                self.norm_history.extend(
                    normalized
                )

        else:

            # 기존 학습 방식과 동일한 정규화
            norm = (
                features - self.baseline_median
            ) / (self.baseline_std + 1e-9)

            idx = self.log_indices

            norm[idx] = np.log(
                features[idx]
                / self.baseline_median[idx]
            )

            self.norm_history.append(norm)

        # 5. 경보 이후 GBM RUL 추론
        rul_min = None

        if i < BASE_END:
            status = 'warming_up'

        elif alarm_state['fpt'] is None:
            status = 'monitoring'

        else:
            status = 'alarm'

            recent = np.array(self.norm_history)

            current = recent[-1]
            mean_10 = (
                pd.DataFrame(recent, columns=FEATS)
                .rolling(10, min_periods=1)
                .mean()
                .iloc[-1]
                .to_numpy()
            )

            diff_10 = (
                recent[-1] - recent[-11]
            ) / 10

            elapsed = i - alarm_state['fpt']

            X = np.concatenate([
                current,
                mean_10,
                diff_10,
                [elapsed]
            ]).reshape(1, -1)

            assert X.shape == (1, 40)

            prediction = predict_gbm(
                self.gbm, X
            )[0]

            rul_min = float(
                prediction * INTERVAL_MIN
            )

        # 6. 대시보드 및 API에 전달할 결과
        return {
            'index': i,
            'age_min': i * INTERVAL_MIN,
            'rms': rms,
            'rms_ratio': alarm_state['ratio'],
            'instant_ratio': surge_state['instant_ratio'],
            'hi_raw': hi_raw,
            'hi': hi,
            'hi_ratio': hi_ratio,
            'surge': surge_state['surge'],
            'surge_index': surge_state['surge_index'],
            'alarm': alarm_state['alarm'],
            'fpt': alarm_state['fpt'],
            'rul_min': rul_min,
            'status': status
        }
