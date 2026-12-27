import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import fta_algorithm as algo
from fta_model import ModelError, collect_basic_events, make_demo_model, missing_basic_events, normalize_model
from security import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB

os.environ['FTA_OFFLINE'] = '1'
stored_model = make_demo_model()
version = 0


def replace_model(model):
    global stored_model, version
    stored_model = model
    version += 1
    return model_response()


def model_response():
    model = normalize_model(copy.deepcopy(stored_model))
    return dict(ok=True, model=model, version=version, missing=missing_basic_events(model))


def handle(path, body, files):
    if path == '/api/health':
        return dict(ok=True, limits=dict(max_upload_mb=MAX_UPLOAD_MB),
                    recognizer=dict(available=True, engine='RapidOCR + OpenCV'))
    if path == '/api/demo':
        return replace_model(make_demo_model())
    if path == '/api/model':
        if body is None:
            return model_response()
        if not isinstance(body.get('model'), dict):
            raise ModelError('请求体必须包含 model 对象')
        if body.get('base_version') is not None and body['base_version'] != version:
            return dict(model_response(), ok=False, status=409, conflict=True, error='模型已更新，请重试。')
        return replace_model(normalize_model(body['model']))
    if path == '/api/recognize':
        from recognizer import recognize_fault_tree_image
        if len(files) != 1 or files[0][0] != 'image':
            raise ValueError('请选择一张故障树图片')
        image = Path('/input/0').read_bytes()
        if len(image) > MAX_UPLOAD_BYTES:
            raise ValueError(f'图片文件过大：最大允许 {MAX_UPLOAD_MB} MB')
        identified = recognize_fault_tree_image(image)
        result = replace_model(normalize_model(identified['model']))
        return dict(result, engine=identified['engine'], warnings=identified['warnings'])
    if path in CALCULATE:
        raw = (body or {}).get('model')
        model = normalize_model(raw if isinstance(raw, dict) else copy.deepcopy(stored_model))
        return CALCULATE[path](model)
    raise ValueError('未知计算操作')


def dispatch(path, body_json, fields_json, files_json):
    try:
        result = handle(path, json.loads(body_json), json.loads(files_json))
    except (ModelError, ValueError) as exc:
        result = dict(ok=False, error=str(exc))
    return json.dumps(result, ensure_ascii=False, allow_nan=False)

