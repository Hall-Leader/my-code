function plainFiles(files) {
  return Array.from(files, file => ({ file, path: file.webkitRelativePath || file.name }));
}

async function droppedFiles(transfer) {
  const fallback = plainFiles(transfer.files);
  const entries = Array.from(transfer.items, item => item.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.some(entry => entry.isDirectory)) return fallback;

  async function collect(entry) {
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      return [{ file, path: entry.fullPath.slice(1) }];
    }
    const reader = entry.createReader();
    const files = [];
    while (true) {
      const children = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      if (!children.length) return files;
      for (const child of children) files.push(...await collect(child));
    }
  }
  const result = [];
  for (const entry of entries) result.push(...await collect(entry));
  return result;
}

function filePicker(section, accepts, change) {
  const zone = section.querySelector('.drop-zone');
  const count = zone.querySelector('.file-count');
  const clear = zone.querySelector('.clear-files');
  const inputs = [...zone.querySelectorAll('input')];
  const entries = new Map();
  let locked = false;
  let message = '';
  let nextId = 0;

  function update() {
    count.textContent = (entries.size ? `已加载 ${entries.size} 个文件` : '尚未选择文件') + message;
    clear.disabled = locked || !entries.size;
    for (const input of inputs) input.disabled = locked;
  }
  function add(files) {
    if (locked) return;
    let skipped = 0;
    for (const item of files) {
      if (!accepts(item.file.name)) {
        skipped++;
        continue;
      }
      const identity = JSON.stringify([item.path, item.file.size, item.file.lastModified]);
      if (!entries.has(identity)) entries.set(identity, { ...item, id: String(++nextId) });
    }
    message = skipped ? `，已跳过 ${skipped} 个不支持的文件` : '';
    update();
    change([...entries.values()]);
  }
  for (const input of inputs) input.addEventListener('change', () => {
    add(plainFiles(input.files));
    input.value = '';
  });
  clear.addEventListener('click', () => {
    entries.clear();
    message = '';
    update();
    change([]);
  });
  zone.addEventListener('dragover', event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = locked ? 'none' : 'copy';
    zone.classList.toggle('over', !locked);
  });
  zone.addEventListener('dragleave', event => {
    if (!zone.contains(event.relatedTarget)) zone.classList.remove('over');
  });
  zone.addEventListener('drop', async event => {
    if (!event.dataTransfer.types.includes('Files')) return;
    event.preventDefault();
    zone.classList.remove('over');
    if (locked) return;
    try { add(await droppedFiles(event.dataTransfer)); }
    catch (error) { count.textContent = `拖入文件读取失败：${error.message}`; }
  });
  return { lock(value) { locked = value; update(); } };
}

for (const eventName of ['dragover', 'drop']) {
  window.addEventListener(eventName, event => {
    if (event.dataTransfer.types.includes('Files')) event.preventDefault();
  });
}

function drawLine(canvas, points, axisLabel) {
  const [xs, ys] = points;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const bounds = { left: 79, top: 12, right: width - 16, bottom: height - 36 };
  const minX = xs[0], maxX = xs.at(-1);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const formatTick = value => {
    const magnitude = Math.abs(value);
    return magnitude && (magnitude < .001 || magnitude >= 10_000)
      ? value.toExponential(2) : Number(value.toPrecision(4)).toString();
  };
  ctx.font = '11px system-ui, sans-serif';
  ctx.fillStyle = '#4b5d70';
  ctx.strokeStyle = '#dce4ef';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let tick = 0; tick <= 4; tick++) {
    const fraction = tick / 4;
    const x = bounds.left + (bounds.right - bounds.left) * fraction;
    const y = bounds.bottom - (bounds.bottom - bounds.top) * fraction;
    ctx.moveTo(bounds.left, y);
    ctx.lineTo(bounds.right, y);
    ctx.moveTo(x, bounds.top);
    ctx.lineTo(x, bounds.bottom);
    ctx.textAlign = 'right';
    ctx.fillText(formatTick(minY + (maxY - minY) * fraction), bounds.left - 6, y + 4);
    ctx.textAlign = 'center';
    ctx.fillText(formatTick(minX + (maxX - minX) * fraction), x, bounds.bottom + 14);
  }
  ctx.stroke();
  ctx.fillText(axisLabel, (bounds.left + bounds.right) / 2, height - 4);
  ctx.save();
  ctx.translate(12, (bounds.top + bounds.bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText('幅值', 0, 0);
  ctx.restore();
  ctx.strokeStyle = '#1858a8';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  xs.forEach((value, index) => {
    const x = bounds.left + (maxX === minX ? 0 : (value - minX) / (maxX - minX)) * (bounds.right - bounds.left);
    const y = bounds.bottom - (maxY === minY ? .5 : (ys[index] - minY) / (maxY - minY)) * (bounds.bottom - bounds.top);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    if (xs.length === 1) ctx.lineTo(x + 2, y);
  });
  ctx.stroke();
}

const diagnosis = document.getElementById('diagnosis');
const diagnosisForm = diagnosis.querySelector('form');
const active = diagnosisForm.elements.active;
const diagnosisStatus = diagnosis.querySelector('[role=status]');
const diagnosisDetails = diagnosis.querySelector('pre');
const table = diagnosis.querySelector('.table-wrap');
const tableBody = table.querySelector('tbody');
const waveforms = document.getElementById('waveforms');
const waveMeta = document.getElementById('wave-meta');
const graphs = [...waveforms.querySelectorAll('figure')];
const jobButtons = [...diagnosis.querySelectorAll('.actions button')];
let diagnosisFiles = [];
let waveformData = null;
const results = new Map();
const resultRows = new Map();
const statusNames = { Normal: '正常', IR: '内圈故障', OR: '外圈故障', Ball: '滚动体故障' };

function refreshDetails() {
  const record = results.get(active.value);
  diagnosisDetails.hidden = !record;
  diagnosisDetails.textContent = record ? JSON.stringify(record, null, 2) : '';
  for (const [id, row] of resultRows) row.setAttribute('aria-selected', id === active.value);
}

function chooseFile() {
  waveforms.hidden = true;
  waveformData = null;
  refreshDetails();
}

function putResult(item, record) {
  results.set(item.id, record);
  let row = resultRows.get(item.id);
  if (!row) {
    row = tableBody.insertRow();
    resultRows.set(item.id, row);
    const open = document.createElement('button');
    open.type = 'button';
    open.textContent = item.path;
    open.addEventListener('click', () => { active.value = item.id; chooseFile(); });
    row.insertCell().append(open);
    row.insertCell();
    row.insertCell();
  }
  const verdict = record.result?.verdict;
  row.cells[1].textContent = record.ok ? (verdict?.state ? '完成' : '待复核') : '失败';
  row.cells[2].textContent = record.error || statusNames[verdict?.state] || verdict?.state || verdict?.reason || '请查看详情';
  table.hidden = false;
}

const diagnosisPicker = filePicker(diagnosis, name => /\.(mat|xls|xlsx|csv)$/i.test(name), files => {
  const previous = active.value;
  diagnosisFiles = files;
  active.replaceChildren(...files.map(item => new Option(item.path, item.id)));
  if (files.some(item => item.id === previous)) active.value = previous;
  else chooseFile();
  if (!files.length) {
    results.clear();
    resultRows.clear();
    tableBody.replaceChildren();
    table.hidden = true;
    diagnosisStatus.textContent = '';
    refreshDetails();
  }
  active.disabled = !files.length;
  for (const button of jobButtons) button.disabled = !files.length;
});
active.addEventListener('change', chooseFile);

function signalForm(item) {
  const body = new FormData();
  body.set('file', item.file);
  body.set('directory', item.path.slice(0, Math.max(0, item.path.lastIndexOf('/'))));
  body.set('fs', diagnosisForm.elements.fs.value);
  body.set('rpm', diagnosisForm.elements.rpm.value);
  return body;
}

function lockDiagnosis(value) {
  diagnosisPicker.lock(value);
  active.disabled = value;
  diagnosisForm.elements.fs.disabled = value;
  diagnosisForm.elements.rpm.disabled = value;
  for (const button of jobButtons) button.disabled = value;
  for (const row of resultRows.values()) row.querySelector('button').disabled = value;
}

function drawWaveforms() {
  if (!waveformData) return;
  const { charts, fs } = waveformData;
  ['time', 'fft', 'envelope'].forEach((key, index) => {
    const figure = graphs[index];
    figure.hidden = !charts[key];
    if (charts[key]) drawLine(figure.querySelector('canvas'), charts[key],
      key !== 'time' ? '频率 (Hz)' : fs ? '时间 (s)' : '样本点');
  });
}
new ResizeObserver(drawWaveforms).observe(waveforms);

async function plotCurrent() {
  const item = diagnosisFiles.find(item => item.id === active.value);
  if (!item || !diagnosisForm.reportValidity()) return;
  const body = signalForm(item);
  lockDiagnosis(true);
  diagnosisStatus.textContent = `正在读取 ${item.path}…`;
  waveforms.hidden = true;
  waveformData = null;
  try {
    const data = await offlineApi('/api/waveform', { body });
    waveformData = data;
    const rate = value => Number(value.toFixed(3));
    const scale = data.resampled ? `${rate(data.input_fs)} Hz → ${rate(data.fs)} Hz（诊断用重采样）`
      : data.fs ? `${rate(data.fs)} Hz` : '采样率未知，横轴为样本点';
    const spectrum = data.charts.fft ? ` · 频谱使用前 ${data.spectrum_samples.toLocaleString()} 点` : '';
    waveMeta.textContent = `${item.path} · ${data.samples.toLocaleString()} 点 · ${scale}${spectrum}`;
    waveforms.hidden = false;
    drawWaveforms();
    diagnosisStatus.textContent = '波形已绘制';
  } catch (error) { diagnosisStatus.textContent = `绘图失败：${error.message}`; }
  finally { lockDiagnosis(false); }
}

async function runDiagnosis(files) {
  if (!files.length || !diagnosisForm.reportValidity()) return;
  const settings = signalForm(files[0]);
  lockDiagnosis(true);
  try {
    let failed = 0;
    let review = 0;
    for (const [index, item] of files.entries()) {
      settings.set('file', item.file);
      settings.set('directory', item.path.slice(0, Math.max(0, item.path.lastIndexOf('/'))));
      diagnosisStatus.textContent = `正在诊断 ${index + 1}/${files.length}：${item.path}`;
      try {
        const result = await offlineApi('/api/diagnose', { body: settings });
        if (!result.result?.verdict?.state) review++;
        putResult(item, result);
      } catch (error) {
        failed++;
        putResult(item, { ok: false, error: error.message });
      }
      resultRows.get(item.id).querySelector('button').disabled = true;
      if (active.value === item.id) refreshDetails();
    }
    diagnosisStatus.textContent = `诊断结束。成功 ${files.length - failed - review}，失败 ${failed}${review ? `，待复核 ${review}` : ''}。`;
  } finally { lockDiagnosis(false); }
}

document.getElementById('plot').addEventListener('click', plotCurrent);
document.getElementById('diagnose-one').addEventListener('click', () => runDiagnosis(diagnosisFiles.filter(item => item.id === active.value)));
diagnosisForm.addEventListener('submit', event => {
  event.preventDefault();
  runDiagnosis(diagnosisFiles);
});

const rul = document.getElementById('rul');
const rulForm = rul.querySelector('form');
const rulButton = rulForm.querySelector('button[type=submit]');
const rulStatus = rul.querySelector('[role=status]');
const rulDetails = rul.querySelector('pre');
let rulFiles = [];
const rulPicker = filePicker(rul, name => /^(acc|temp)_[\w.-]+\.csv$/.test(name), files => {
  rulFiles = files;
  rulButton.disabled = !files.some(item => item.file.name.startsWith('acc_'));
  rulStatus.textContent = '';
  rulDetails.hidden = true;
});
rulForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (rulButton.disabled) return;
  const body = new FormData(rulForm);
  body.delete('files');
  for (const { file } of rulFiles) body.append('files', file);
  rulPicker.lock(true);
  rulButton.disabled = true;
  rulForm.elements.condition.disabled = true;
  rulDetails.hidden = true;
  rulStatus.textContent = '正在预测剩余寿命…';
  try {
    const data = await offlineApi('/api/rul', { body });
    rulStatus.textContent = data.result.estimate === null
      ? `已处理 ${data.result.n_files} 个文件。点预测至少需要 ${data.sequence_length} 个振动文件。`
      : `预测完成。剩余寿命估计 ${data.result.estimate.rul_hours} 小时。`;
    rulDetails.textContent = JSON.stringify(data, null, 2);
    rulDetails.hidden = false;
  } catch (error) { rulStatus.textContent = `预测失败：${error.message}`; }
  finally {
    rulPicker.lock(false);
    rulButton.disabled = false;
    rulForm.elements.condition.disabled = false;
  }
});
