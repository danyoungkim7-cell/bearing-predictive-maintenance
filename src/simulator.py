"""원본 진동 데이터를 순차적으로 제공하는 센서 시뮬레이터."""

from .config import BEARINGS, raw_dir, INTERVAL_MIN
from .preprocessing import read_signal


def measurement_files(bearing):

    if bearing not in BEARINGS:
        raise ValueError(f'Unknown bearing: {bearing}')

    files = sorted(
        raw_dir(bearing).glob('acc_*.csv'),
        key=lambda p: int(p.stem.split('_')[-1])
    )

    if not files:
        raise FileNotFoundError(bearing)

    return files


def replay_measurements(bearing):

    files = measurement_files(bearing)

    for i, path in enumerate(files):

        if int(path.stem.split('_')[-1]) != i + 1:
            raise ValueError(f'Missing measurement: {path}')

        yield {
            'bearing_id': bearing,
            'index': i,
            'age_min': i * INTERVAL_MIN,
            'signal': read_signal(path)
        }
