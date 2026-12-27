// Runs in a dedicated worker so the page stays responsive during model inference.
let python;
let payload;

const sessions = new Map();
const runtimeURL = new URL('https://embedded.invalid/');
function bytes(chunks) {
  const base64 = chunks.join('');
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(base64);
  const raw = atob(base64);
  const data = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) data[i] = raw.charCodeAt(i);
  return data;
}
self.fetch = async request => {
  const url = new URL(typeof request === 'string' || request instanceof URL ? request : request.url);
  const name = url.pathname.slice(1);
  if (url.origin !== runtimeURL.origin || !Object.hasOwn(payload.runtime, name)) {
    throw new Error(`资源未内嵌：${url}`);
  }
  return new Response(bytes(payload.runtime[name]), {headers: {
    'Content-Type': name.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream'
  }});
};

async function setup(data) {
  payload = data;
  python = await loadPyodide({indexURL: runtimeURL.href, env: {BFDA_HOME: '/app'}});
  await python.loadPackage(payload.base);
  installFiles();
  python.runPython('import sys; sys.path[:0] = ["/app", "/app/src", "/vendor"]');
  python.runPython(payload.python);
}
function installFiles() {
  for (const [name, b64] of Object.entries(payload.files)) {
    python.FS.mkdirTree(name.slice(0, name.lastIndexOf('/')));
    python.FS.writeFile(name, bytes(b64));
  }
  payload.files = null;
}
let inferenceReady;
async function setupInference() {
  if (!inferenceReady) inferenceReady = (async () => {
    if (typeof WebAssembly.Suspending !== 'function' || typeof WebAssembly.promising !== 'function') {
      throw new Error('请用支持 WebAssembly JSPI 的新版 Chrome、Edge 或 Chromium 打开此文件。');
    }
    await python.loadPackage(payload.inference);
    const glue = URL.createObjectURL(new Blob([bytes(payload.runtime['ort-wasm-simd-threaded.mjs'])], {type:'text/javascript'}));

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmBinary = bytes(payload.runtime['ort-wasm-simd-threaded.wasm']);
    ort.env.wasm.wasmPaths = {mjs: glue};
    ort.env.logLevel = 'error';
  })();
  return inferenceReady;
}
self.openONNX = async (path, external) => {
  if (!sessions.has(path)) {
    const parts = external ? [{path: external, data: python.FS.readFile(`${path}.data`)}] : undefined;
    const session = await ort.InferenceSession.create(python.FS.readFile(path), {executionProviders:['wasm'], externalData:parts});
    sessions.set(path, session);
  }
  const session = sessions.get(path);
  return JSON.stringify({inputs:session.inputNames, outputs:session.outputNames});
};
self.runONNX = async (path, name, shapeJson, input) => {
  const session = sessions.get(path);
  const buffer = input.getBuffer('f32');
  let result;
  try {
    const tensor = new ort.Tensor('float32', new Float32Array(buffer.data), JSON.parse(shapeJson));
    result = await session.run({[name]:tensor});
  } finally {
    buffer.release();
  }
  return session.outputNames.map(key => {
    const t = result[key];
    return [Array.from(t.dims), t.data];
  });
};

let queue = Promise.resolve();
self.onmessage = ({data}) => {
  queue = queue.then(async () => {
    const {id, path, body, fields, files} = data;
    try {
      if (id === 0) {
        await setup(data.payload);
        self.postMessage({id, result:{ok:true}});
        return;
      }
      const requiresInference = ['/api/diagnose', '/api/rul', '/api/recognize'].includes(path);
      if (requiresInference) await setupInference();
      if (path === '/api/waveform' && files[0]?.file.name.toLowerCase().endsWith('.xls')) {
        await python.loadPackage(['xlrd']);
      }
      // Use numbered paths here. The Python handlers validate and stage original filenames.
      python.FS.mkdirTree('/input');
      for (let i = 0; i < files.length; i++) {
        python.FS.writeFile(`/input/${i}`, new Uint8Array(await files[i].file.arrayBuffer()));
      }
      const dispatch = python.globals.get('dispatch');
      const args = [path, JSON.stringify(body), JSON.stringify(fields), JSON.stringify(files.map(f => [f.field, f.file.name]))];
      try {
        const out = requiresInference ? await dispatch.callPromising(...args) : dispatch(...args);
        self.postMessage({id, result:JSON.parse(out)});
      } finally {
        dispatch.destroy();
      }
    } catch (e) {
      console.error(e);
      self.postMessage({id, error:String(e.message || e)});
    } finally {
      if (python && files) for (let i = 0; i < files.length; i++) {
        const path = `/input/${i}`;
        if (python.FS.analyzePath(path).exists) python.FS.unlink(path);
      }
    }
  });
};

