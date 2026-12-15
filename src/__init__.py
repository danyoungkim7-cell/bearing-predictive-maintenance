"""베어링 예지보전: RMS 경보 + 경보 이후 GBM 잔여수명 예측.

모듈
- config    : 경로, 베어링 목록, 공통 상수
- features  : npz 히스토그램·FFT에서 진동 특징 추출, 베어링별 정상 기준 정규화
- alarm     : RMS 2배 경보(배치·실시간), SAE·HI 경보 유틸리티
- rul       : 경보 이후 입력 구성, GBM, Alarm-age 기준선, LOBO 평가
- metrics   : 평가 지표
"""
