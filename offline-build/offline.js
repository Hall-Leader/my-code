/* The original page calls this the same way it called the server. All requests stay in this HTML. */
const pendingRequests = new Map();
let worker;
let boot;
let nextRequest = 0;
async function startOfflineEngine() {
  if (document.readyState === 'loading') {
    await new Promise(resolve => document.addEventListener('DOMContentLoaded', resolve, {once:true}));
  }
  if (!boot) boot = new Promise((resolve, reject) => {
    const source = document.getElementById('offline-worker');
    const data = document.getElementById('offline-resources');
    const url = URL.createObjectURL(new Blob([source.textContent], {type:'text/javascript'}));
    worker = new Worker(url);
    source.remove();
    worker.onmessage = ({data: {id, result, error}}) => {
      const request = pendingRequests.get(id);
      if (!request) return;
      pendingRequests.delete(id);
      if (id === 0) URL.revokeObjectURL(url);
      if (error) request.reject(new Error(error));
      else request.resolve(result);
    };
    worker.onerror = event => {
      for (const request of pendingRequests.values()) request.reject(new Error(event.message || '本地计算引擎启动失败'));
      pendingRequests.clear();
    };
    pendingRequests.set(0, {resolve, reject});
    worker.postMessage({id:0, payload:JSON.parse(data.textContent)});
    data.remove();
  });
  return boot;
}
async function offlineApi(path, options = {}) {
  await startOfflineEngine();
  const signal = options.signal;
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  const files = [];
  const fields = {};
  let body = null;
  if (options.body instanceof FormData) {
    for (const [field, value] of options.body) {
      if (value instanceof File) files.push({field, file:value});
      else fields[field] = value;
    }
    const limit = path === '/api/recognize' ? 20 : 512;
    if (files.reduce((sum, entry) => sum + entry.file.size, 0) > limit * 1024 * 1024) {
      throw new Error(`文件合计大小超过 ${limit} MB`);
    }
  } else if (options.body) body = JSON.parse(options.body);
  const id = ++nextRequest;
  const result = await new Promise((resolve, reject) => {
    pendingRequests.set(id, {resolve, reject});
    worker.postMessage({id, path, body, fields, files});
  });
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  if (!result.ok) {
    const error = new Error(result.error || '计算失败');
    error.data = result;
    error.status = result.status || 400;
    throw error;
  }
  return result;
}
