"""CPU ONNX API subset used by the original bearing pipeline and RapidOCR."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from js import openONNX, runONNX
from pyodide.ffi import run_sync


class SessionOptions:
    pass


GraphOptimizationLevel = SimpleNamespace(ORT_ENABLE_ALL=99)


def get_device():
    return 'CPU'


def get_available_providers():
    return ['CPUExecutionProvider']


class InferenceSession:
    def __init__(self, path, sess_options=None, providers=None):
        path = Path(path)
        self.path = str(path)
        external = f'{path.name}.data' if Path(f'{path}.data').exists() else ''
        names = json.loads(run_sync(openONNX(self.path, external)))
        self.inputs = [SimpleNamespace(name=name) for name in names['inputs']]
        self.outputs = [SimpleNamespace(name=name) for name in names['outputs']]

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_modelmeta(self):
        meta = Path(self.path).with_suffix('.metadata.json')
        return SimpleNamespace(custom_metadata_map=json.loads(meta.read_text()) if meta.exists() else {})

    def run(self, output_names, inputs):
        (name, array), = inputs.items()
        array = np.ascontiguousarray(array, dtype=np.float32)
        result = run_sync(runONNX(self.path, name, json.dumps(array.shape), array))
        outputs = {}
        for index, meta in enumerate(self.outputs):
            shape, data = result[index]
            outputs[meta.name] = np.asarray(data.to_py(), dtype=np.float32).reshape(tuple(shape.to_py()))
        return [outputs[name] for name in output_names]

