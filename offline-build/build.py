import ast
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile

work = Path(__file__).resolve().parent
runtime = work / 'runtime'
repo = work.parent
out = repo / 'offline-output'
apps = {
    'bearing': (repo / 'bearing-fault-system', '轴承故障诊断与寿命预测.html'),
    'fault': (repo / 'fault-tree-web', '故障树分析.html'),
}


def text(path):
    return Path(path).read_text(encoding='utf-8-sig')


def b64(data):
    return base64.b64encode(data).decode('ascii')


def chunks(encoded):
    return [encoded[i:i+4096] for i in range(0, len(encoded), 4096)]


def local_package(dest, wheel):
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if not name.endswith('/'):
                dest[f'/vendor/{name}'] = b64(archive.read(name))


def fault_calc(path):
    source = text(path)
    lines = source.splitlines()
    collected = ['def _calc_response(title, text, data, **extra):\n    return dict(ok=True, title=title, text=text, data=data, **extra)']
    routes = []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        if node.name in {'_readable_set', '_set_lines', '_ensure_structure', '_ensure_probabilities', '_fmt'}:
            collected.append('\n'.join(lines[node.lineno - 1:node.end_lineno]))
        if node.name.startswith('calc_'):
            route = node.decorator_list[0].args[0].value
            routes.append(f'{route!r}: {node.name}')
            function = '\n'.join(lines[node.lineno - 1:node.end_lineno])
            collected.append(function.replace(f'def {node.name}():', f'def {node.name}(model):').replace('    model = _current_model()\n', ''))
    assert len(routes) == 7
    return '\n\n'.join(collected) + '\nCALCULATE = {' + ', '.join(routes) + '}\n'


def create(app):
    root, filename = apps[app]
    source = root / 'offline'
    payload = dict(runtime={}, files={}, base=['numpy'] if app == 'fault' else ['scipy'],
                   inference=['opencv-python', 'pillow', 'pyclipper', 'shapely', 'pyyaml'] if app == 'fault' else ['xlrd'])
    assets = payload['runtime']
    files = payload['files']

    def add(name, path):
        files[name] = b64(path.read_bytes())

    lock = json.loads(text(runtime/'pyodide-lock.json'))
    selected = {}

    def wheel(name):
        if name in selected:
            return
        record = selected[name] = lock['packages'][name]
        for dep in record['depends']:
            wheel(dep)
        data = (runtime/record['file_name']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == record['sha256'], name
        assets[record['file_name']] = b64(data)

    for name in payload['base'] + payload['inference']:
        wheel(name)
    assets['pyodide-lock.json'] = b64(json.dumps(dict(lock, packages=selected)).encode())
    for name in ('pyodide.asm.wasm', 'python_stdlib.zip',
                 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'):
        data = (runtime/name).read_bytes()
        if name == 'ort-wasm-simd-threaded.mjs':
            # A blob module has no parent path. Pass through the name when wasmBinary is already provided.
            old = b'(new URL("ort-wasm-simd-threaded.wasm",import.meta.url)).href'
            assert data.count(old) == 1
            data = data.replace(old, b'(f.wasmBinary ? "ort-wasm-simd-threaded.wasm" : ' + old + b')')
        assets[name] = b64(data)
    add('/app/onnxruntime.py', work/'onnxruntime.py')
    worker = text(work/'worker.js')
    if app == 'fault':
        # This route and its Excel dependency are only part of the bearing page.
        start = worker.index("      if (path === '/api/waveform'")
        end = worker.index('      // Use numbered paths', start)
        worker = worker[:start] + worker[end:]
    worker_code = '\n'.join([text(runtime/name) for name in (
        'pyodide.js', 'pyodide.asm.js', 'ort.wasm.min.js')] + [worker])
    bridge = text(work/'offline.js')
    if app == 'fault':
        tpl = text(root/'templates/index.html')
        css = text(root/'static/style.css')
        js = text(root/'static/app.js')
        for name in ['fta_model.py','fta_algorithm.py','recognizer.py','security.py']:
            add(f'/app/{name}', root/name)
        for name in text(source/'rapid-files.txt').splitlines():
            add('/vendor/' + name, source/'rapid'/name)
        local_package(files, runtime/'six-1.17.0-py2.py3-none-any.whl')
        payload['python'] = text(source/'fault.py') + '\n' + fault_calc(root/'app.py')
        start = js.index('async function api(')
        end = js.index('function showNetError', start)
        js = js[:start] + 'const api = offlineApi;\n\n' + js[end:]
        js = re.sub(r'  if \(location\.protocol === "file:"\) \{.*?\n  \}\n', '', js, flags=re.S)
        js = js.replace('// api() 已经显示连接失败遮罩，这里不再重复弹 toast', 'showNetError(e.message);')
        js = js.replace('AI 识图：本地引擎未安装（可配置 VLM_API_KEY 或 pip install rapidocr_onnxruntime）', '本地识图引擎不可用')
        js = js.replace('⚠ 后端未连接', '⚠ 本地引擎不可用')
        js = js.replace('(async function init() {', 'document.addEventListener("DOMContentLoaded", async function init() {')
        assert js.rstrip().endswith('})();')
        js = js.rstrip()[:-5] + '});\n'
        js = js.replace('fetch("/static/sample_tree.png")', 'fetch("data:image/png;base64,' + b64((root/'static/sample_tree.png').read_bytes()) + '")')
        tpl = re.sub(r'\s*<ol class="net-help">.*?</ol>', '', tpl, count=1, flags=re.S)
        tpl = tpl.replace('无法连接计算后端服务', '无法启动本地计算引擎').replace('重新连接', '重新加载')
        tpl = tpl.replace('B/S 架构 · FreeFta 一致性算法 · 可视化建模 · AI 识图', '离线单文件版 · 可视化建模 · 故障树计算 · 本地识图')
        # Original event binding expects these elements. Keep server-only controls hidden.
        tpl = re.sub(r'<button([^>]*id="btnAuthToken"[^>]*)>', lambda m: m[0] if 'style=' in m[1] else '<button'+m[1]+' style="display:none">', tpl)
    else:
        for name in text(source/'python-files.txt').splitlines():
            add('/app/' + name, root/name)
        required = ['cnn1d_multitask.onnx','cnn1d_multitask.onnx.data','diagnosis_onnx_meta.json',
                    'handcrafted_features.json','diagnosis_calibration.json','rul_lstm.onnx','rul_lstm.onnx.data','rul_onnx_meta.json']
        for name in required:
            add(f'/app/models/{name}', root/'models'/name)
        for key in ('state', 'size'):
            add(f'/app/models/rf_{key}.npz', source/f'rf_{key}.npz')
        add('/app/data/processed/dataset_manifest.json', source/'dataset_manifest.json')
        for glob in ('openpyxl-*.whl', 'et_xmlfile-*.whl'):
            local_package(files, next(runtime.glob(glob)))
        clean_json = text(source/'json_value.py')
        payload['python'] = text(source/'bearing.py') + '\n\n' + clean_json
        tpl = text(source/'bearing-ui.html')
        css = text(source/'bearing-ui.css')
        js = text(source/'bearing-ui.js')
    assert 'fetch(form.action' not in js and '/static/sample_tree.png' not in js
    tpl = re.sub(r'<link rel="stylesheet"[^>]+>', lambda _: f'<!-- 页面样式（可编辑） -->\n<style>\n{css}\n</style>', tpl, count=1)
    tpl = re.sub(r'<script[^>]*\bsrc="[^"]+"[^>]*></script>', '', tpl)
    assert '{{' not in tpl
    tpl = tpl.replace('</head>', '  <link rel="icon" href="data:,">\n</head>')
    script = lambda s: re.sub(r'</script', r'<\\/script', s, flags=re.I)
    payload['runtime'] = {name: chunks(encoded) for name, encoded in assets.items()}
    payload['files'] = {name: chunks(encoded) for name, encoded in files.items()}
    # Keep the editable markup, styles and page scripts above the bundled resources.
    ending = f'''<!-- 本地计算接口与页面交互（可编辑） -->
<script>
{script(bridge)}
{script(js)}
</script>
<!-- 以下为内嵌运行时、原计算代码、模型和权重。若只改界面，请保留。 -->
<script type="text/plain" id="offline-worker">{script(worker_code)}</script>
<script type="application/json" id="offline-resources">{json.dumps(payload, ensure_ascii=True, indent=1).replace('<', r'\u003c')}</script>
</body>'''
    tpl = tpl.replace('</body>', ending)
    out.mkdir(exist_ok=True)
    dest = out/filename
    dest.write_text(tpl, encoding='utf8', newline='\r\n')
    print(f'{dest}: {dest.stat().st_size:,} bytes')


for app in sys.argv[1:] or apps:
    create(app)

