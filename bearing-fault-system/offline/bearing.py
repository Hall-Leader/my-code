import json
import math
import re
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import numpy as np
from scipy.io.matlab import MatReadError
from bfda.config import MODELS_DIR, PROCESSED_DIR, SIGNAL_SUFFIXES
from bfda.calibration import load_calibration
from bfda.data.excel_io import NeedSamplingRate
from bfda.signal.envelope import envelope
from bfda.gui.tasks import Skipped, diagnose_one, rul_run
from bfda.inference import Diagnostician
from bfda.ort_backend import load_diagnosis_model, load_rul_model
from bfda.rul_predictor import RULPredictor


class Forest:
    """Read the original sklearn tree arrays, without a version-specific pickle."""
    def __init__(self, path):
        with np.load(path) as data:
            self.classes_ = data['classes']
            self.roots = data['roots']
            self.left = data['children_left']
            self.right = data['children_right']
            self.feature = data['feature']
            self.threshold = data['threshold']
            self.missing_left = data['missing_go_to_left']
            self.values = data['values']

    def predict_proba(self, samples):
        result = []
        for row in np.asarray(samples, dtype=np.float32):
            roots = self.roots.copy()
            nodes = roots.copy()
            while True:
                active = self.left[nodes] != -1
                if not active.any():
                    break
                branch = nodes[active]
                values = row[self.feature[branch]]
                go_left = np.where(np.isnan(values), self.missing_left[branch], values <= self.threshold[branch])
                nodes[active] = roots[active] + np.where(go_left, self.left[branch], self.right[branch])
            counts = self.values[nodes]
            result.append((counts / counts.sum(axis=1, keepdims=True)).mean(axis=0))
        return np.asarray(result)

    def predict(self, samples):
        return self.classes_[self.predict_proba(samples).argmax(axis=1)]


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


diagnostician = None
rul_model = None


def optional_positive(fields, field):
    raw = fields.get(field, '').strip()
    if not raw:
        return None
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{field} 必须是有限正数')
    return value


def stage_signal(fields, files, folder):
    if len(files) != 1 or files[0][0] != 'file':
        raise ValueError('请选择一个振动数据文件')
    name = files[0][1]
    if (PureWindowsPath(name).name != name or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or PureWindowsPath(name).is_reserved() or Path(name).suffix.lower() not in SIGNAL_SUFFIXES):
        raise ValueError('文件名或格式无效，支持 .mat、.xls、.xlsx、.csv')
    subdirs = fields.get('directory', '').split('/') if fields.get('directory') else []
    if any(not part or part in ('.', '..') or '\\' in part or '\x00' in part for part in subdirs):
        raise ValueError('文件夹路径无效')
    path = folder.joinpath(*subdirs, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    Path('/input/0').rename(path)
    return path


def diagnose(fields, files, folder):
    global diagnostician
    fs = optional_positive(fields, 'fs')
    rpm = optional_positive(fields, 'rpm')
    path = stage_signal(fields, files, folder)
    if diagnostician is None:
        rf = {key: Forest(MODELS_DIR / f'rf_{key}.npz') for key in ('state', 'size')}
        diagnostician = Diagnostician(load_diagnosis_model(), rf,
            read_json(MODELS_DIR / 'handcrafted_features.json'),
            read_json(PROCESSED_DIR / 'dataset_manifest.json'), load_calibration(MODELS_DIR))
    data = asdict(diagnose_one(diagnostician, path, fs_override=fs, rpm_override=rpm))
    data.pop('source_path', None)
    return dict(ok=True, result=data)


def chart_points(x, y, width=1400):
    """Keep extrema in chronological order when compressing a line for the browser."""
    if y.size <= width * 2:
        return [x.tolist(), y.tolist()]
    length = y.size // width
    rows = y[:length * width].reshape(width, length)
    base = np.arange(width) * length
    extrema = np.sort(np.column_stack((base + rows.argmin(axis=1), base + rows.argmax(axis=1))), axis=1)
    indices = np.unique(np.r_[0, extrema.ravel(), np.arange(length * width, y.size), y.size - 1])
    return [x[indices].tolist(), y[indices].tolist()]


def waveform(fields, files, folder):
    path = stage_signal(fields, files, folder)
    fs_override = optional_positive(fields, 'fs')
    # Signal-reader methods do not use inference models. Use the same reader and
    # resampling as diagnosis, including its metadata precedence.
    reader = Diagnostician(None, {}, {}, {})
    try:
        signal, _, channel = reader.read_mat(path, fs_override=fs_override)
        info = reader.last_fs_info() or {}
    except NeedSamplingRate:
        # Read the channel under a temporary 12 kHz value (which avoids resampling).
        # Leave the time scale unknown so it is displayed in sample indices.
        signal, _, _ = reader.read_mat(path, fs_override=12_000)
        channel = reader.last_excel_info().channel
        info = {}
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError('信号为空或含非有限数值，无法绘制波形')
    fs = info.get('fs_effective')
    axes = np.arange(signal.size, dtype=np.float64)
    if fs:
        axes /= fs
    charts = {'time': chart_points(axes, signal)}
    segment = signal[:65_536]
    if fs and segment.size >= 3:
        window = np.hanning(segment.size)
        frequencies = np.fft.rfftfreq(segment.size, 1 / fs)
        charts['fft'] = chart_points(frequencies, np.abs(np.fft.rfft(segment * window)))
        # The desktop envelope uses the same 0–2 kHz band. Very short inputs
        # cannot be filtered forward and backward, but can still show time/FFT.
        if segment.size > 32 and fs > 4_000:
            env = envelope(segment, fs, band=(0.0, 2000.0))
            upto = np.searchsorted(frequencies, 1000.0, side='right')
            charts['envelope'] = chart_points(frequencies[:upto], np.abs(np.fft.rfft(env * window))[:upto])
    return dict(ok=True, charts=charts, fs=fs, input_fs=info.get('fs_declared'),
                resampled=bool(info.get('resampled')), samples=int(signal.size),
                spectrum_samples=int(segment.size), channel=channel, file=path.name)


def rul(fields, files, folder):
    global rul_model
    condition = fields.get('condition', '').strip()
    if condition not in ('', '1', '2', '3'):
        raise ValueError('工况必须为 1、2、3 或留空')
    names = [name for field, name in files if field == 'files']
    if (len(names) != len(files) or not any(n.startswith('acc_') for n in names)
            or any(not re.fullmatch(r'(?:acc|temp)_[\w.-]+\.csv', n) for n in names)
            or len({n.casefold() for n in names}) != len(names)):
        raise ValueError('请选择同一轴承的 acc_*.csv，可附带 temp_*.csv，文件名须唯一')
    for i, name in enumerate(names):
        Path(f'/input/{i}').rename(folder / name)
    if rul_model is None:
        rul_model = load_rul_model()
    predictor = RULPredictor(rul_model, rul_model.meta)
    result = rul_run(predictor, folder, condition=int(condition) if condition else None)
    if result['estimate'] is not None:
        result['estimate'] = asdict(result['estimate'])
    return dict(ok=True, sequence_length=predictor.sequence_length, result=result)


def dispatch(path, body_json, fields_json, files_json):
    with TemporaryDirectory() as temp:
        try:
            handler = {'/api/diagnose': diagnose, '/api/waveform': waveform, '/api/rul': rul}[path]
            result = handler(json.loads(fields_json), json.loads(files_json), Path(temp))
        except Skipped as exc:
            result = dict(ok=False, code='sampling_rate_required', error=str(exc.__cause__ or exc))
        except (ValueError, TypeError, KeyError, IndexError, EOFError, OSError, BadZipFile, MatReadError, ParseError) as exc:
            result = dict(ok=False, error=str(exc).replace(temp + '/', '').replace('/input/0', '选中的文件'))
    return json.dumps(json_value(result), ensure_ascii=False, allow_nan=False)
