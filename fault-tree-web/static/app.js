/* =============================================================================
   前端页面与交互代码（输入/建模/输出代码）
   功能：SVG 可视化建模、右键编辑、概率弹窗、AI 图片上传、计算结果展示
   ============================================================================= */
"use strict";

/* ----------------------------- 全局状态 ----------------------------- */
let model = { top: "T", nodes: [], edges: [] };
let selectedId = null;
let view = { x: 0, y: 0, w: 1280, h: 720 };   // SVG viewBox
let pendingCalc = null;                        // 补概率后继续的计算类型
let dragState = null;                          // 节点拖动 / 画布平移状态
const resultRecords = [];                      // 已生成计算结果的文本记录，用于导出

/* 模型同步控制（对应代码审阅 第 2、3 项）：
   - serverVersion：后端返回的模型版本号，旧版本请求会被服务端拒绝（409）；
   - syncSeq / syncAbort：只接受最新一次同步响应，并取消尚未完成的旧请求；
   - maxUploadMb：后端 /api/health 返回的上传上限（默认 20MB）。 */
let serverVersion = 0;
let syncSeq = 0;
let syncAbort = null;
let syncTimer = null;
let maxUploadMb = 20;

/* 拖动时的局部渲染缓存（对应代码审阅 第 17 项） */
const nodeEls = new Map();                     // 节点 id -> <g>
const edgeEls = [];                            // 连线 <path>，带 _from / _to
const dragRaf = { id: 0, ids: null, key: null };

const svg = document.getElementById("ftaCanvas");
const nodeLayer = document.getElementById("nodeLayer");
const edgeLayer = document.getElementById("edgeLayer");
const NS = "http://www.w3.org/2000/svg";

/* ----------------------------- 工具函数 ----------------------------- */
const $ = (id) => document.getElementById(id);

function toast(msg, type = "") {
  const el = $("toast");
  el.textContent = msg;
  el.className = "toast show " + type;
  clearTimeout(el._timer);
  el._timer = setTimeout(() => { el.className = "toast"; }, 2800);
}

/* 访问令牌（仅在服务端设置 FTA_API_TOKEN 时需要） */
function getToken() {
  try { return sessionStorage.getItem("ftaToken") || ""; } catch (e) { return ""; }
}

function setToken(value) {
  try {
    if (value) sessionStorage.setItem("ftaToken", value);
    else sessionStorage.removeItem("ftaToken");
  } catch (e) { /* 浏览器隐私模式禁用存储时忽略 */ }
}

function showAuthModal() {
  const mask = $("authModal");
  if (!mask) return;
  mask.style.display = "flex";
  const input = $("authTokenInput");
  if (input) {
    input.value = getToken();
    setTimeout(() => input.focus(), 60);
  }
  const err = $("authError");
  if (err) err.textContent = "";
}

function submitAuthToken() {
  const input = $("authTokenInput");
  const value = (input && input.value ? input.value : "").trim();
  if (!value) {
    $("authError").textContent = "请输入访问令牌";
    return;
  }
  setToken(value);
  location.reload();
}

async function api(path, options = {}) {
  const opts = Object.assign({}, options);
  const headers = Object.assign({}, options.headers || {});
  const token = getToken();
  if (token) headers["X-FTA-Token"] = token;
  opts.headers = headers;

  let resp;
  try {
    resp = await fetch(path, opts);
  } catch (e) {
    if (e && e.name === "AbortError") throw e;
    showNetError(
      `浏览器无法连接后端服务（${location.protocol === "file:" ? "当前以 file:// 方式打开网页" : location.origin}）。
` +
      "请通过 start-server.bat 启动服务，或运行 python app.py 后访问 http://127.0.0.1:8000 。"
    );
    throw new Error("无法连接后端服务");
  }
  let data = {};
  try { data = await resp.json(); } catch (e) { data = {}; }
  if (resp.status === 401) {
    showAuthModal();
    const err = new Error(data.error || "未授权：请填写访问令牌");
    err.status = 401;
    err.data = data;
    throw err;
  }
  if (!resp.ok || data.ok === false) {
    if (resp.status === 404 && path === "/api/health") {
      showNetError("后端已连接，但未找到 API 路由（404）。请确认运行的是本项目 app.py，且没有打开错误目录。");
    }
    const err = new Error(data.error || `请求失败(${resp.status})`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  hideNetError();
  return data;
}

function showNetError(msg) {
  $("netErrorMsg").textContent = msg || "";
  $("netErrorMask").style.display = "flex";
  $("engineStatus").textContent = "⚠ 后端未连接";
  $("engineStatus").style.background = "rgba(239,68,68,.22)";
}

function hideNetError() {
  $("netErrorMask").style.display = "none";
}

/* 复制到剪贴板（对应代码审阅 第 18 项）：
   HTTP 局域网访问不是安全上下文，navigator.clipboard 可能不可用，
   因此提供 textarea + execCommand("copy") 降级方案。 */
async function copyText(text) {
  const value = String(text == null ? "" : text);
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(value);
      return true;
    } catch (e) { /* 继续尝试降级方案 */ }
  }
  try {
    const area = document.createElement("textarea");
    area.value = value;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.top = "-1000px";
    area.style.left = "-1000px";
    document.body.appendChild(area);
    area.select();
    area.setSelectionRange(0, area.value.length);
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  } catch (e) {
    return false;
  }
}

/* ----------------------------- 导出工具 ----------------------------- */
function downloadBlob(filename, blob) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

function downloadText(filename, text) {
  downloadBlob(filename, new Blob([text], { type: "text/plain;charset=utf-8" }));
}

function timestampName(prefix, ext) {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return `${prefix}-${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}.${ext}`;
}

function modelExportBounds() {
  if (!model.nodes.length) return { x: 0, y: 0, w: 1200, h: 700 };
  const xs = model.nodes.map(n => Number(n.x) || 0);
  const ys = model.nodes.map(n => Number(n.y) || 0);
  const minX = Math.min(...xs) - 140;
  const maxX = Math.max(...xs) + 140;
  const minY = Math.min(...ys) - 90;
  const maxY = Math.max(...ys) + 150;
  return { x: minX, y: minY, w: Math.max(400, maxX - minX), h: Math.max(300, maxY - minY) };
}

function buildExportSvg() {
  const bounds = modelExportBounds();
  const clone = svg.cloneNode(true);
  clone.setAttribute("xmlns", NS);
  clone.setAttribute("xmlns:xlink", "http://www.w3.org/1999/xlink");
  clone.setAttribute("viewBox", `${bounds.x} ${bounds.y} ${bounds.w} ${bounds.h}`);
  clone.setAttribute("width", String(bounds.w));
  clone.setAttribute("height", String(bounds.h));
  const oldBg = clone.querySelector(".canvas-bg");
  if (oldBg) oldBg.remove();
  const bg = svgEl("rect", {
    x: bounds.x, y: bounds.y, width: bounds.w, height: bounds.h, fill: "#ffffff"
  });
  // 导出为独立 SVG 时，外部 style.css 不会生效，必须内嵌关键样式
  const style = svgEl("style");
  style.textContent = `
    text { font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif; }
    .edge-line { fill: none; stroke: #94a3b8; stroke-width: 1.8; }
    .gate-line { fill: none; stroke: #334155; stroke-width: 2; }
    .event-rect { stroke-width: 2; }
    .event-circle { stroke-width: 2; }
    .node-label { font-size: 13px; font-weight: 600; fill: #1f2d3d; }
    .node-id { font-size: 12px; fill: #475569; }
    .node-prob { font-size: 11px; fill: #0f766e; }
  `;
  clone.insertBefore(style, clone.firstChild);
  clone.insertBefore(bg, style.nextSibling);
  return { clone, bounds, svgText: new XMLSerializer().serializeToString(clone) };
}

function exportModelImage() {
  if (!model.nodes.length) { toast("当前没有故障树模型可导出", "error"); return; }
  const format = ($("exportImageFormat") || {}).value || "png";
  const { svgText, bounds } = buildExportSvg();
  if (format === "svg") {
    downloadBlob(timestampName("fault-tree-model", "svg"),
      new Blob([svgText], { type: "image/svg+xml;charset=utf-8" }));
    toast("故障树模型已导出为 SVG", "ok");
    return;
  }
  // PNG：SVG -> Image -> Canvas -> PNG
  const blob = new Blob([svgText], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = () => {
    const scale = 2;
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.round(bounds.w * scale));
    canvas.height = Math.max(1, Math.round(bounds.h * scale));
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.drawImage(img, 0, 0);
    canvas.toBlob((pngBlob) => {
      downloadBlob(timestampName("fault-tree-model", "png"), pngBlob);
      URL.revokeObjectURL(url);
      toast("故障树模型已导出为 PNG 图片", "ok");
    }, "image/png");
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    toast("PNG 导出失败，请尝试导出 SVG 格式", "error");
  };
  img.src = url;
}

function exportResultText(record) {
  if (!record) return;
  const NL = String.fromCharCode(10);
  downloadText(timestampName('fault-tree-' + (record.title || 'result'), 'txt'),
    '【' + (record.title || '计算结果') + '】' + NL + (record.text || '') + NL);
  toast('计算结果已导出为 TXT', 'ok');
}

function exportAllResults() {
  if (!resultRecords.length) { toast('当前没有计算结果可导出', 'error'); return; }
  const NL = String.fromCharCode(10);
  const now = new Date().toLocaleString('zh-CN');
  let text = '网页版故障树计算程序 - 计算结果' + NL;
  text += '导出时间：' + now + NL;
  text += '结果数量：' + resultRecords.length + NL;
  text += '='.repeat(60) + NL + NL;
  resultRecords.forEach((r, i) => {
    text += '【' + (i + 1) + '. ' + (r.title || '计算结果') + '】' + NL;
    if (r.comparison) text += '关键重要度降序：' + r.comparison + NL;
    text += (r.text || '') + NL + NL;
    text += '-'.repeat(60) + NL + NL;
  });
  downloadText(timestampName('fault-tree-all-results', 'txt'), text);
  toast('全部计算结果已导出为 TXT', 'ok');
}

function getNode(id) { return model.nodes.find(n => n.id === id); }
function isGateNode(id) { const n = getNode(id); return n && n.type !== "basic"; }
function childrenOf(id) { return model.edges.filter(e => e.from === id).map(e => e.to); }
function getParentId(id) {
  const e = model.edges.find(e => e.to === id);
  return e ? e.from : null;
}

function selfAndDescendants(id) {
  const out = [];
  const stack = [id];
  while (stack.length) {
    const cur = stack.pop();
    if (!cur || out.includes(cur)) continue;
    out.push(cur);
    childrenOf(cur).forEach(k => stack.push(k));
  }
  return out;
}


function currentModel() {
  return JSON.parse(JSON.stringify(model));
}

function nextId(prefix) {
  let max = 0;
  const re = new RegExp("^" + prefix + "(\\d+)$", "i");
  const values = new Set();
  model.nodes.forEach(n => {
    values.add(n.id || "");
    values.add(n.event_id || n.id || "");
    values.add((n.event_id || n.id || "").toUpperCase());
  });
  values.forEach(v => {
    const m = re.exec(v);
    if (m) max = Math.max(max, parseInt(m[1], 10));
  });
  return prefix + (max + 1);
}

function collectBasics() {
  const map = new Map();
  model.nodes.filter(n => n.type === "basic").forEach(n => {
    const eventId = (n.event_id || n.id).toUpperCase();
    if (!map.has(eventId) || (n.prob_known && !map.get(eventId).prob_known)) {
      map.set(eventId, { ...n, id: eventId, event_id: eventId });
    }
  });
  return Array.from(map.values()).sort((a, b) => a.id.localeCompare(b.id, "zh-CN", { numeric: true }));
}

function missingBasics() {
  return collectBasics().filter(b => !b.prob_known || b.probability === null || b.probability === undefined || b.probability === "");
}

/* ----------------------------- 模型同步（防旧请求覆盖） ----------------------------- */
function syncModel() {
  clearTimeout(syncTimer);
  syncTimer = setTimeout(() => { pushModel(); }, 350);
}

async function pushModel(retried = false) {
  const seq = ++syncSeq;
  if (syncAbort) {
    try { syncAbort.abort(); } catch (e) { /* 忽略 */ }
  }
  const controller = (typeof AbortController !== "undefined") ? new AbortController() : null;
  syncAbort = controller;

  try {
    const data = await api("/api/model", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: currentModel(), base_version: serverVersion }),
      signal: controller ? controller.signal : undefined
    });
    // 旧响应晚到：直接丢弃，绝不用旧模型覆盖用户最新编辑
    if (seq !== syncSeq) return;
    if (typeof data.version === "number") serverVersion = data.version;
    // 服务端可能补充 id_conflict / common_cause 标记，只合并标记，不改本地坐标与名称
    mergeServerFlags(data.model);
  } catch (e) {
    if (e && e.name === "AbortError") return;
    if (seq !== syncSeq) return;
    if (e && e.status === 409 && e.data && typeof e.data.version === "number") {
      // 版本冲突：采用服务端版本号，把本地最新模型重发一次
      serverVersion = e.data.version;
      if (!retried) { pushModel(true); return; }
    }
    toast("模型同步失败：" + e.message, "error");
  }
}

/* 只同步服务端计算出的冲突/共因标记，避免旧响应覆盖本地编辑 */
function mergeServerFlags(serverModel) {
  if (!serverModel || !Array.isArray(serverModel.nodes)) return;
  const byId = new Map();
  serverModel.nodes.forEach(n => { if (n && n.id) byId.set(String(n.id), n); });
  let changed = false;
  model.nodes.forEach(n => {
    const remote = byId.get(String(n.id));
    const conflict = !!(remote && remote.id_conflict);
    const common = !!(remote && remote.common_cause);
    if (!!n.id_conflict !== conflict) { n.id_conflict = conflict; changed = true; }
    if (!!n.common_cause !== common) { n.common_cause = common; changed = true; }
  });
  if (changed) render(); else { updateConflictBox(); }
}

/* ----------------------------- 渲染代码 ----------------------------- */
function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== null) el.textContent = text;
  return el;
}

function wrapName(name, max = 9) {
  if (!name) return [];
  if (name.length <= max) return [name];
  const lines = [];
  for (let i = 0; i < name.length; i += max) lines.push(name.slice(i, i + max));
  return lines.slice(0, 2);
}

function edgePathFor(fromId, toId) {
  const p = getNode(fromId), c = getNode(toId);
  if (!p || !c) return "";
  const sy = p.y + (p.type === "basic" ? 0 : 62);
  const ty = c.y - (c.type === "basic" ? 42 : 34);
  const midY = (sy + ty) / 2;
  return `M ${p.x} ${sy} L ${p.x} ${midY} L ${c.x} ${midY} L ${c.x} ${ty}`;
}

function render() {
  svg.setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${view.h}`);

  /* 画连线：父门底部 -> 子事件顶部（沿 FreeFta 正交走线风格） */
  edgeLayer.textContent = "";
  edgeEls.length = 0;
  model.edges.forEach(e => {
    const d = edgePathFor(e.from, e.to);
    if (!d) return;
    const path = svgEl("path", { d, class: "edge-line" });
    path._from = e.from;
    path._to = e.to;
    edgeEls.push(path);
    edgeLayer.appendChild(path);
  });

  /* 画节点 */
  nodeLayer.textContent = "";
  nodeEls.clear();
  model.nodes.forEach(n => {
    const isDropTarget = dragState && dragState.type === "node" && dragState.dropTargetId === n.id;
    const g = svgEl("g", {
      class: "fta-node" + (n.id === selectedId ? " selected" : "") + (isDropTarget ? " drop-target" : ""),
      "data-id": n.id, transform: `translate(${n.x},${n.y})`
    });

    if (n.type === "basic") {
      const circle = svgEl("ellipse", {
        cx: 0, cy: 0, rx: 48, ry: 38,
        fill: n.id_conflict ? "#fee2e2" : "#dcfce7",
        stroke: n.id_conflict ? "#dc2626" : "#16a34a",
        class: "event-circle" + (n.id === selectedId ? " node-selected" : "")
      });
      g.appendChild(circle);
      wrapName(n.name || n.id, 8).forEach((line, idx) => {
        g.appendChild(svgEl("text", { x: 0, y: -10 + idx * 14, "text-anchor": "middle", class: "node-label" }, line));
      });
      const displayEventId = (n.event_id || n.id).toUpperCase();
      g.appendChild(svgEl("text", { x: 0, y: 18, "text-anchor": "middle", class: "node-id" }, displayEventId));
      const probText = n.prob_known && n.probability !== null && n.probability !== ""
        ? `p=${Number(n.probability).toFixed(4).replace(/0+$/, "").replace(/\.$/, "")}`
        : "p=未输入";
      g.appendChild(svgEl("text", { x: 0, y: 54, "text-anchor": "middle", class: "node-prob" }, probText));
      if (n.common_cause) {
        g.appendChild(svgEl("text", { x: 0, y: -52, "text-anchor": "middle",
          fill: "#b45309", "font-size": 11, "font-weight": "bold" }, "⚠共因"));
      }
      if (n.id_conflict) {
        g.appendChild(svgEl("text", { x: 0, y: -52, "text-anchor": "middle",
          fill: "#dc2626", "font-size": 11, "font-weight": "bold" }, "⚠重复编号"));
      }
    } else {
      const rect = svgEl("rect", {
        x: -70, y: -32, width: 140, height: 56, rx: 5,
        fill: n.id_conflict ? "#fee2e2" : (n.type === "top" ? "#fef3c7" : "#e0f2fe"),
        stroke: n.id_conflict ? "#dc2626" : (n.type === "top" ? "#d97706" : "#0284c7"),
        class: "event-rect" + (n.id === selectedId ? " node-selected" : "")
      });
      g.appendChild(rect);
      g.appendChild(svgEl("text", { x: 0, y: -8, "text-anchor": "middle", class: "node-label" }, n.name || n.id));
      g.appendChild(svgEl("text", { x: 0, y: 10, "text-anchor": "middle", class: "node-id" }, (n.event_id || n.id).toUpperCase()));

      const gate = n.gate || "OR";
      const pathD = gate === "AND"
        ? "M -34 26 Q 0 60 34 26 L 24 58 L -24 58 Z"
        : "M -34 26 Q 0 66 34 26 L 26 56 Q 0 46 -26 56 Z";
      g.appendChild(svgEl("path", { d: pathD, fill: "none", stroke: "#334155", "stroke-width": 2, class: "gate-line" }));
      if (gate === "AND") {
        g.appendChild(svgEl("circle", { cx: 0, cy: 44, r: 6, fill: "#334155" }));
      } else {
        g.appendChild(svgEl("line", { x1: 0, y1: 34, x2: 0, y2: 54, stroke: "#334155", "stroke-width": 2 }));
        g.appendChild(svgEl("line", { x1: -10, y1: 44, x2: 10, y2: 44, stroke: "#334155", "stroke-width": 2 }));
      }
      g.appendChild(svgEl("text", { x: 0, y: 66, "text-anchor": "middle", class: "node-id" }, gate));
      if (n.id_conflict) {
        g.appendChild(svgEl("text", { x: 0, y: -45, "text-anchor": "middle",
          fill: "#dc2626", "font-size": 11, "font-weight": "bold" }, "⚠重复编号"));
      }
    }
    nodeEls.set(n.id, g);
    nodeLayer.appendChild(g);
  });
  updateSummary();
}

/* 拖动时只更新被拖动子树与相关连线的几何位置（对应代码审阅 第 17 项） */
function updateGeometry(ids) {
  if (!ids || !nodeEls.size) return;
  ids.forEach(id => {
    const g = nodeEls.get(id);
    const n = getNode(id);
    if (g && n) g.setAttribute("transform", `translate(${n.x},${n.y})`);
  });
  edgeEls.forEach(path => {
    if (ids.has(path._from) || ids.has(path._to)) {
      const d = edgePathFor(path._from, path._to);
      if (d) path.setAttribute("d", d);
    }
  });
}

function scheduleFullRender() {
  // 若已有一帧“局部更新”待执行，取消它并改为整树重绘，
  // 保证落点高亮等结构变化不会被局部渲染吞掉。
  if (dragRaf.id) {
    cancelAnimationFrame(dragRaf.id);
    dragRaf.id = 0;
  }
  dragRaf.ids = null;
  dragRaf.id = requestAnimationFrame(() => {
    dragRaf.id = 0;
    render();
  });
}

/* 拖动节点：每一帧最多渲染一次；落点高亮变化时才重建整个 SVG */
function scheduleDragRender() {
  if (!dragState || dragState.type !== "node") {
    scheduleFullRender();
    return;
  }
  const key = dragState.dropTargetId || "";
  if (key !== dragRaf.key) {
    dragRaf.key = key;
    scheduleFullRender();
    return;
  }
  (dragState.ids || []).forEach(id => {
    if (!dragRaf.ids) dragRaf.ids = new Set();
    dragRaf.ids.add(id);
  });
  if (dragRaf.id) return;
  dragRaf.id = requestAnimationFrame(() => {
    dragRaf.id = 0;
    const ids = dragRaf.ids || new Set();
    dragRaf.ids = null;
    updateGeometry(ids);
  });
}

function cancelPendingRender() {
  if (dragRaf.id) {
    cancelAnimationFrame(dragRaf.id);
    dragRaf.id = 0;
  }
  dragRaf.ids = null;
  dragRaf.key = null;
}

function svgPointFromClient(clientX, clientY) {
  const r = svg.getBoundingClientRect();
  const sx = view.w / r.width;
  const sy = view.h / r.height;
  return { x: view.x + (clientX - r.left) * sx, y: view.y + (clientY - r.top) * sy };
}

function updateSummary() {
  const basics = collectBasics();
  const middles = model.nodes.filter(n => n.type === "middle").length;
  const causeCounts = {};
  model.nodes.filter(n => n.type === "basic").forEach(n => {
    const id = (n.event_id || n.id).toUpperCase();
    causeCounts[id] = (causeCounts[id] || 0) + 1;
  });
  const causeIds = Object.keys(causeCounts).filter(id => causeCounts[id] > 1)
    .sort((a, b) => a.localeCompare(b, "zh-CN", { numeric: true }));
  const topNode = getNode(model.top);

  /* 安全渲染：名称可能来自导入 JSON / API / AI 识图，必须用 textContent，
     不能拼接 innerHTML（对应代码审阅 第 4 项：DOM XSS）。 */
  const summary = $("modelSummary");
  summary.textContent = "";
  const rows = [
    `顶事件：${topNode ? (topNode.name + "（" + model.top + "）") : "无"}`,
    `中间事件：${middles} 个`,
    `底事件：${basics.length} 个`,
    `共因事件：${causeIds.length ? causeIds.join("、") : "无"}`,
    `逻辑门：${model.nodes.filter(n => n.type !== "basic").length} 个`,
    `连线：${model.edges.length} 条`,
    `模型同步：自动（计算前即时上传）`,
  ];
  rows.forEach((text, index) => {
    if (index > 0) summary.appendChild(document.createElement("br"));
    summary.appendChild(document.createTextNode(text));
  });
  updateMissingBox();
  updateConflictBox();
}

function refreshConflictFlags() {
  const counts = {};
  model.nodes.forEach(n => {
    const id = (n.event_id || n.id).toUpperCase();
    counts[id] = (counts[id] || 0) + 1;
  });
  model.nodes.forEach(n => {
    const id = (n.event_id || n.id).toUpperCase();
    if (n.type === "basic") {
      n.id_conflict = false;
      n.common_cause = counts[id] > 1;
    } else {
      n.id_conflict = counts[id] > 1;
    }
  });
}

function updateConflictBox() {
  const conflicts = model.nodes.filter(n => n.id_conflict);
  if (!conflicts.length) {
    $("conflictBox").style.display = "none";
    return;
  }
  const ids = Array.from(new Set(conflicts.map(n => (n.event_id || n.id).toUpperCase())));
  $("conflictList").textContent = ids.join("、");
  $("conflictBox").style.display = "block";
}

function updateMissingBox() {
  const miss = missingBasics();
  if (miss.length === 0) {
    $("missingBox").style.display = "none";
    return;
  }
  $("missingList").textContent = miss.map(b => b.id).join("、");
  $("missingBox").style.display = "block";
}

/* ----------------------------- 编辑操作 ----------------------------- */
function selectNode(id) {
  selectedId = id;
  render();
}

function addNode(type) {
  const selected = getNode(selectedId);
  const parent = selected && selected.type !== "basic" ? selected : getNode(model.top);
  if (!parent) { toast("请先载入示例或上传图片", "error"); return; }
  if (parent.type === "basic") { toast("底事件不能添加子节点", "error"); return; }

  const prefix = type === "basic" ? "X" : "M";
  const id = nextId(prefix);
  const kids = childrenOf(parent.id);
  const maxX = kids.length
    ? Math.max(...kids.map(k => (getNode(k) ? getNode(k).x : parent.x - 150)))
    : parent.x - 150;
  const node = {
    id,
    name: type === "basic" ? "底事件" + id : "中间事件" + id,
    type,
    x: maxX + 100,
    y: parent.y + 120,
  };
  if (type === "basic") {
    node.probability = null;
    node.prob_known = false;
    node.event_id = id.toUpperCase();
  } else {
    node.gate = "OR";
    node.event_id = id.toUpperCase();
  }
  model.nodes.push(node);
  model.edges.push({ from: parent.id, to: id });
  selectNode(id);
  render();
  syncModel();
  toast(`已添加${type === "basic" ? "底事件" : "中间事件"} ${id}`, "ok");
}

function deleteNode(id) {
  const n = getNode(id);
  if (!n) return;
  if (n.type === "top") { toast("顶事件不能删除", "error"); return; }
  if (!confirm(`确定要删除事件 ${id}（${n.name || id}）及其所有子事件吗？`)) return;

  // 与 FreeFta 一致：删除中间事件时，其整棵子树一起从树中移除。
  const ids = new Set(selfAndDescendants(id));
  model.nodes = model.nodes.filter(x => !ids.has(x.id));
  model.edges = model.edges.filter(e => !ids.has(e.from) && !ids.has(e.to));
  if (ids.has(selectedId)) selectedId = null;
  render();
  syncModel();
  toast(`已删除事件 ${id}`, "ok");
}

function reparentNode(nodeId, newParentId) {
  const node = getNode(nodeId);
  const newParent = getNode(newParentId);
  if (!node || !newParent || node.type === "top") return false;
  if (newParent.type === "basic") return false;
  if (nodeId === newParentId) return false;

  const subtree = selfAndDescendants(nodeId);
  if (subtree.includes(newParentId)) return false; // 不能把节点拖到自己的子树下

  const oldParentId = getParentId(nodeId);
  if (oldParentId === newParentId) return false; // 父事件没变，只移动位置

  // 与 FreeFta 的 ftaPanelCanvas_MouseUp 一致：
  // 拖到新门节点后，挂到该门下面，并按新父节点已有子节点重新定位。
  const siblings = childrenOf(newParentId).filter(id => id !== nodeId);
  const maxX = siblings.length
    ? Math.max(...siblings.map(id => (getNode(id) ? getNode(id).x : newParent.x - 150)))
    : newParent.x - 150;
  const targetX = maxX + 160;
  const targetY = newParent.y + 120;
  const dx = targetX - node.x;
  const dy = targetY - node.y;

  model.edges = model.edges.filter(e => e.to !== nodeId);
  model.edges.push({ from: newParentId, to: nodeId });
  subtree.forEach(id => {
    const item = getNode(id);
    if (item) { item.x += dx; item.y += dy; }
  });
  render();
  syncModel();
  toast(`已把 ${nodeId} 移到 ${newParentId} 下`, "ok");
  return true;
}

function applyEventIdChange(node, newId) {
  const isBasic = node.type === "basic";
  if (isBasic) {
    const oldEventId = (node.event_id || node.id).toUpperCase();
    if (oldEventId === newId) return;

    // 与 AI 识图逻辑一致：手动编辑也是“按图元”修改。
    // 如果目标编号已存在，则当前图元加入该编号组，形成共因事件并共享概率；
    // 如果目标编号不存在，则当前图元单独使用该编号。
    const targetGroup = model.nodes.filter(x => x.type === "basic" && x !== node &&
      (x.event_id || x.id).toUpperCase() === newId);
    const knownTarget = targetGroup.find(x =>
      x.prob_known && x.probability !== null && x.probability !== undefined && x.probability !== "");
    const knownSelf = node.prob_known && node.probability !== null &&
      node.probability !== undefined && node.probability !== "";
    const sharedProb = knownTarget ? knownTarget.probability : (knownSelf ? node.probability : null);

    // 当前图元需要一个唯一的内部 id；已有同编号图元时使用 X5__2、X5__3……
    const usedIds = new Set(model.nodes.filter(x => x !== node).map(x => x.id.toUpperCase()));
    let nid = newId;
    let suffix = 2;
    while (usedIds.has(nid.toUpperCase())) {
      nid = `${newId}__${suffix++}`;
    }

    const oldInternal = node.id;
    node.id = nid;
    node.event_id = newId;
    node.id_conflict = false;
    model.edges.forEach(e => {
      if (e.from === oldInternal) e.from = nid;
      if (e.to === oldInternal) e.to = nid;
    });
    if (selectedId === oldInternal) selectedId = nid;

    // 共因事件的所有图元共享同一个概率。
    if (sharedProb !== null) {
      model.nodes
        .filter(x => x.type === "basic" && (x.event_id || x.id).toUpperCase() === newId)
        .forEach(x => {
          x.probability = sharedProb;
          x.prob_known = true;
        });
    }
  } else {
    const oldId = node.id;
    if (oldId.toUpperCase() === newId) return;
    if (model.nodes.some(x => x !== node && x.id.toUpperCase() === newId)) {
      throw new Error(`节点编号 ${newId} 已存在，请换一个编号`);
    }
    node.id = newId;
    node.event_id = newId;
    model.edges.forEach(e => {
      if (e.from === oldId) e.from = newId;
      if (e.to === oldId) e.to = newId;
    });
    if (model.top === oldId) model.top = newId;
    if (selectedId === oldId) selectedId = newId;
  }
  refreshConflictFlags();
}

function renameNode(id) {
  const n = getNode(id);
  if (!n) return;
  const oldDisplayId = (n.event_id || n.id).toUpperCase();
  $("renameModalTitle").textContent = `编辑事件 ${oldDisplayId}`;
  $("renameIdInput").value = n.type === "top" ? "T0" : oldDisplayId;
  $("renameIdInput").disabled = n.type === "top";
  $("renameInput").value = n.name || "";
  $("renameError").textContent = "";
  $("renameModal").style.display = "flex";
  if (n.type !== "top") $("renameIdInput").focus();

  $("renameSubmit").onclick = () => {
    const newId = n.type === "top" ? "T0" : $("renameIdInput").value.trim().toUpperCase();
    const newName = $("renameInput").value.trim() || newId;
    if (!newId) {
      $("renameError").textContent = "请输入事件编号";
      return;
    }
    if (n.type === "basic" && !/^X\d+$/.test(newId)) {
      $("renameError").textContent = "底事件编号必须以 X 开头，例如 X1";
      return;
    }
    if (n.type !== "basic" && !/^(T|A|M|G)\d+$/.test(newId)) {
      $("renameError").textContent = "顶/中间事件编号必须以 T、A、M 或 G 开头，例如 M1、G1";
      return;
    }
    try {
      applyEventIdChange(n, newId);
    } catch (err) {
      $("renameError").textContent = err.message;
      return;
    }
    if (n.type === "basic") {
      model.nodes.forEach(x => {
        if (x.type === "basic" && (x.event_id || x.id).toUpperCase() === newId) {
          x.name = newName;
        }
      });
    } else {
      n.name = newName;
    }
    $("renameModal").style.display = "none";
    render();
    syncModel();
    const sameIdCount = model.nodes.filter(x => x.type === "basic" &&
      (x.event_id || x.id).toUpperCase() === newId).length;
    toast(sameIdCount > 1 ? `已设置为共因事件 ${newId}（${sameIdCount} 处，概率共享）` : `事件已更新为 ${newId}`, "ok");
  };
}

function toggleGate(id) {
  const n = getNode(id);
  if (!n || n.type === "basic") return;
  n.gate = n.gate === "AND" ? "OR" : "AND";
  render();
  syncModel();
  toast(`${id} 逻辑门已切换为 ${n.gate === "AND" ? "与门(AND)" : "或门(OR)"}`, "ok");
}

/* ----------------------------- 概率弹窗 ----------------------------- */
function openProbModal(ids = null, afterCalc = null) {
  const list = ids ? collectBasics().filter(b => ids.includes(b.id.toUpperCase()) || ids.includes(b.id) || ids.includes((b.event_id || b.id).toUpperCase())) : missingBasics();
  if (list.length === 0) {
    if (afterCalc) { pendingCalc = afterCalc; calculate(afterCalc); }
    else toast("所有底事件概率均已输入", "ok");
    return;
  }
  pendingCalc = afterCalc;
  $("probModalTitle").textContent = (ids && ids.length === 1) ? "修改底事件发生概率" : "请补充底事件发生概率";
  const body = $("probModalBody");
  body.textContent = "";
  list.forEach(b => {
    const row = document.createElement("div");
    row.className = "prob-row";
    const idEl = document.createElement("span");
    idEl.className = "pid"; idEl.textContent = b.id.toUpperCase();
    const nameEl = document.createElement("span");
    nameEl.className = "pname"; nameEl.textContent = b.name || "";
    const input = document.createElement("input");
    input.type = "number"; input.step = "0.0001"; input.min = "0"; input.max = "1";
    input.placeholder = "0 ~ 1";
    input.value = (b.prob_known && b.probability !== null && b.probability !== "") ? b.probability : "";
    input.dataset.id = b.id.toUpperCase();
    row.append(idEl, nameEl, input);
    body.appendChild(row);
  });
  $("probError").textContent = "";
  $("probModal").style.display = "flex";
  setTimeout(() => body.querySelector("input")?.focus(), 60);
}

function submitProbabilities() {
  const inputs = Array.from($("probModalBody").querySelectorAll("input"));
  const map = {};
  for (const input of inputs) {
    const id = input.dataset.id;
    const v = input.value.trim();
    if (v === "") { $("probError").textContent = `请填写 ${id} 的概率`; input.focus(); return; }
    const num = Number(v);
    if (!Number.isFinite(num) || num < 0 || num > 1) {
      $("probError").textContent = `${id} 的概率必须在 0~1 之间`; input.focus(); return;
    }
    map[id] = num;
  }
  model.nodes.forEach(n => {
    if (n.type === "basic") {
      const ev = (n.event_id || n.id).toUpperCase();
      if (map[ev] !== undefined) {
        n.probability = map[ev];
        n.prob_known = true;
      }
    }
  });
  $("probModal").style.display = "none";
  render();
  syncModel();
  toast("概率已保存并同步到底层计算数据", "ok");
  if (pendingCalc) {
    const kind = pendingCalc;
    pendingCalc = null;
    calculate(kind);
  }
}

/* ----------------------------- 计算与结果展示 ----------------------------- */
const PROB_KINDS = new Set(["topprobability", "probimportance", "criticalimportance"]);

async function calculate(kind) {
  if (PROB_KINDS.has(kind)) {
    const miss = missingBasics();
    if (miss.length > 0) {
      toast("请先在弹窗中补充缺失的底事件概率", "error");
      openProbModal(null, kind);
      return;
    }
  }
  const names = {
    cutsets: "割集与最小割集", mincutsets: "最小割集", topprobability: "顶事件发生概率",
    structure: "底事件结构重要度", probimportance: "底事件概率重要度",
    criticalimportance: "底事件关键重要度", truthtable: "底事件与顶事件真值表"
  };
  toast("正在计算 " + names[kind] + "…");
  try {
    const data = await api(`/api/calculate/${kind}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: currentModel(), version: serverVersion })
    });
    addResultCard(data);
    toast("计算完成", "ok");
  } catch (e) {
    if (e && e.status === 401) return;
    const msg = e.message || String(e);
    const mm = /以下底事件缺少发生概率[:：]?\s*([Xx0-9、]+)/.exec(msg);
    if (mm) {
      const ids = mm[1].split(/[、,]/).map(s => s.trim()).filter(Boolean);
      toast("缺少底事件概率，请补录", "error");
      openProbModal(ids, kind);
      return;
    }
    addErrorCard(names[kind] || "计算", msg);
  }
}

function addResultCard(data) {
  const container = $("resultsContainer");
  const empty = container.querySelector(".empty-result");
  if (empty) empty.remove();
  const card = document.createElement("div");
  card.className = "result-card";
  const h = document.createElement("h4");
  h.textContent = `【${data.title || "计算结果"}】`;
  const actions = document.createElement("div");
  actions.className = "card-actions";
  const copy = document.createElement("button");
  copy.className = "btn"; copy.textContent = "复制全部文本";
  copy.onclick = async () => {
    const ok = await copyText(data.text || "");
    if (ok) toast("已复制到剪贴板", "ok");
    else toast("复制失败：请手动选中文本复制，或改用 HTTPS 访问", "error");
  };
  const exportTxt = document.createElement("button");
  exportTxt.className = "btn"; exportTxt.textContent = "导出 TXT";
  exportTxt.onclick = () => exportResultText(data);
  const close = document.createElement("button");
  close.className = "btn"; close.textContent = "关闭";
  close.onclick = () => card.remove();
  actions.append(copy, exportTxt, close);
  card.append(h, actions);
  resultRecords.unshift({ title: data.title || "计算结果", text: data.text || "", comparison: data.comparison || "" });
  if (data.comparison) {
    const chain = document.createElement("div");
    chain.className = "comparison-chain";
    chain.textContent = "关键重要度降序：  " + data.comparison;
    card.appendChild(chain);
  }
  const pre = document.createElement("pre");
  pre.textContent = data.text || "";
  card.appendChild(pre);
  container.insertBefore(card, container.firstChild);
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function addErrorCard(title, message) {
  const container = $("resultsContainer");
  const empty = container.querySelector(".empty-result");
  if (empty) empty.remove();
  const card = document.createElement("div");
  card.className = "result-card";
  card.style.background = "#450a0a";
  const h = document.createElement("h4");
  h.textContent = `【${title}】执行失败`;
  const pre = document.createElement("pre");
  pre.textContent = message;
  const close = document.createElement("button");
  close.className = "btn"; close.textContent = "关闭";
  close.onclick = () => card.remove();
  card.append(h, close, pre);
  container.insertBefore(card, container.firstChild);
}

/* ----------------------------- 模型结构校验 ----------------------------- */
/* 导入 JSON / 自动布局前的结构校验（对应代码审阅 第 10 项）。
   返回空字符串表示结构可用。 */
function modelGraphError(m) {
  const nodes = Array.isArray(m && m.nodes) ? m.nodes : [];
  const edges = Array.isArray(m && m.edges) ? m.edges : [];
  if (nodes.length === 0) return "模型中没有节点";
  const ids = new Set();
  for (const n of nodes) {
    if (!n || typeof n !== "object") return "节点格式不正确";
    const id = String(n.id == null ? "" : n.id).trim();
    if (!id) return "存在没有编号的节点";
    if (ids.has(id)) return `节点编号重复：${id}`;
    ids.add(id);
  }
  const children = new Map();
  const parentOf = new Map();
  for (const e of edges) {
    if (!e || typeof e !== "object") continue;
    const from = String(e.from == null ? "" : e.from);
    const to = String(e.to == null ? "" : e.to);
    if (!ids.has(from) || !ids.has(to)) continue;
    if (parentOf.has(to) && parentOf.get(to) !== from) {
      return `节点 ${to} 有多个父节点（故障树要求每个子事件只有一个父事件）`;
    }
    parentOf.set(to, from);
    if (!children.has(from)) children.set(from, []);
    children.get(from).push(to);
  }
  const state = new Map();   // 1=访问中，2=已完成
  const visit = (id) => {
    const st = state.get(id);
    if (st === 1) return true;
    if (st === 2) return false;
    state.set(id, 1);
    const kids = children.get(id) || [];
    for (const k of kids) if (visit(k)) return true;
    state.set(id, 2);
    return false;
  };
  for (const id of ids) {
    if (visit(id)) return "模型存在环（例如 T → M1 → T），请先修正连线";
  }
  return "";
}

/* ----------------------------- 自动布局 ----------------------------- */
function autoLayout() {
  const top = getNode(model.top);
  if (!top) { toast("模型为空", "error"); return; }
  const graphError = modelGraphError(model);
  if (graphError) {
    toast("无法自动排列：" + graphError, "error");
    return;
  }

  // 与 FreeFta 的 FtaTmEvent.AutoArrange 相同的相对排列算法，
  // 仅按当前网页节点尺寸放大水平/垂直间距，避免节点重叠。
  const COL_W = 150;
  const ROW_H = 160;
  const total = {};
  function countLeaves(id, visiting) {
    if (visiting.has(id)) throw new Error("模型存在环，无法自动排列");
    const kids = childrenOf(id);
    if (kids.length === 0) { total[id] = 1; return 1; }
    visiting.add(id);
    let sum = 0;
    kids.forEach(k => { sum += countLeaves(k, visiting); });
    visiting.delete(id);
    total[id] = sum;
    return sum;
  }
  try {
    countLeaves(model.top, new Set());
  } catch (err) {
    toast(err.message, "error");
    return;
  }

  function place(id, parentId, visiting) {
    if (visiting.has(id)) return;
    const n = getNode(id);
    if (!n) return;
    visiting.add(id);
    const kids = childrenOf(id);
    const all = total[id] || 0;

    if (!parentId) {
      n.x = Math.trunc(all / 2) * COL_W + 50;
      n.y = 100;
    } else {
      const parent = getNode(parentId);
      const basicKids = kids.filter(k => getNode(k) && getNode(k).type === "basic");
      const middleKids = kids.filter(k => getNode(k) && getNode(k).type !== "basic");
      const parentKids = childrenOf(parentId);
      const parentBasicCount = parentKids.filter(k => getNode(k) && getNode(k).type === "basic").length;
      const middleSiblings = parentKids.filter(k => getNode(k) && getNode(k).type !== "basic");

      let baseX = parent.x - Math.trunc((total[parentId] || 0) / 2 - parentBasicCount) * COL_W;
      for (let i = 0; i < middleSiblings.indexOf(id); i++) {
        baseX += (total[middleSiblings[i]] || 0) * COL_W;
      }
      n.x = baseX + Math.trunc((total[id] || 0) / 2 * COL_W);
      n.y = parent.y + ROW_H;

      // 先放当前节点的直接底事件子节点，再递归排列中间事件子节点。
      basicKids.forEach((kidId, idx) => {
        const kid = getNode(kidId);
        if (!kid) return;
        kid.y = n.y + ROW_H;
        if (all % 2 !== 0) {
          kid.x = n.x - (Math.trunc(all / 2) - idx) * COL_W;
        } else {
          kid.x = n.x - Math.floor((all + 1) / 2 - idx) * COL_W + COL_W / 2;
        }
      });
      middleKids.forEach(kidId => place(kidId, id, visiting));
      visiting.delete(id);
      return;
    }

    const basicKids = kids.filter(k => getNode(k) && getNode(k).type === "basic");
    const middleKids = kids.filter(k => getNode(k) && getNode(k).type !== "basic");
    basicKids.forEach((kidId, idx) => {
      const kid = getNode(kidId);
      if (!kid) return;
      kid.y = n.y + ROW_H;
      if (all % 2 !== 0) {
        kid.x = n.x - (Math.trunc(all / 2) - idx) * COL_W;
      } else {
        kid.x = n.x - Math.floor((all + 1) / 2 - idx) * COL_W + COL_W / 2;
      }
    });
    middleKids.forEach(kidId => place(kidId, id, visiting));
    visiting.delete(id);
  }

  place(model.top, null, new Set());
  fitView();
  render();
  syncModel();
  toast("已按 FreeFta 规则自动排列", "ok");
}

function fitView() {
  if (!model.nodes.length) return;
  const xs = model.nodes.map(n => n.x), ys = model.nodes.map(n => n.y);
  const minX = Math.min(...xs) - 150, maxX = Math.max(...xs) + 150;
  const minY = Math.min(...ys) - 80, maxY = Math.max(...ys) + 120;
  view.x = minX; view.y = minY;
  view.w = Math.max(700, maxX - minX); view.h = Math.max(500, maxY - minY);
}

/* ----------------------------- 缩放与平移 ----------------------------- */
function applyViewBox() {
  svg.setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${view.h}`);
}

function zoomAt(factor) {
  const r = svg.getBoundingClientRect();
  const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
  const p = svgPointFromClient(cx, cy);
  const nw = Math.min(6000, Math.max(240, view.w * factor));
  const nh = Math.min(6000, Math.max(240, view.h * factor));
  view.x = p.x - (p.x - view.x) * (nw / view.w);
  view.y = p.y - (p.y - view.y) * (nh / view.h);
  view.w = nw; view.h = nh;
  // 缩放只改变 viewBox，不需要重建 SVG 节点（对应代码审阅 第 17 项）
  applyViewBox();
}

/* ----------------------------- 图片识别与模型导入导出 ----------------------------- */
async function uploadImage(file) {
  if (!file) return;
  const limit = maxUploadMb * 1024 * 1024;
  if (file.size > limit) {
    toast(`图片过大（${(file.size / 1048576).toFixed(1)} MB），请压缩到 ${maxUploadMb} MB 以内`, "error");
    return;
  }
  const fd = new FormData();
  fd.append("image", file);
  toast("AI 正在识别故障树图片，请稍候…");
  try {
    const data = await api("/api/recognize", { method: "POST", body: fd });
    applyModel(data.model || model, data.version);
    if (data.warnings && data.warnings.length) {
      toast("识别完成（含提示）：" + data.warnings[0], "error");
      addErrorCard("AI 图片识别", data.warnings.join("\n"));
    } else {
      toast(`识别完成（引擎：${data.engine || "local"}）`, "ok");
    }
    const miss = missingBasics();
    if (miss.length > 0) {
      openProbModal(miss.map(b => b.id));
    }
  } catch (e) {
    if (e && e.status === 401) return;
    addErrorCard("AI 图片识别", e.message);
  }
}

function applyModel(m, version) {
  if (!m || !Array.isArray(m.nodes) || m.nodes.length === 0) {
    toast("识别结果为空", "error"); return false;
  }
  const graphError = modelGraphError(m);
  if (graphError) {
    toast("模型结构不合法：" + graphError, "error");
    return false;
  }
  m.nodes.forEach(n => {
    n.id = String(n.id).trim();
    if (!n.event_id) n.event_id = n.id.toUpperCase();
    if (n.type === "basic") {
      if (n.prob_known === undefined) n.prob_known = !(n.probability === null || n.probability === undefined || n.probability === "");
    } else if (!n.gate) n.gate = "OR";
  });
  if (!m.top || !m.nodes.some(n => n.id === m.top)) {
    const t = m.nodes.find(n => n.type === "top") || m.nodes.find(n => n.type !== "basic");
    m.top = t ? t.id : m.nodes[0].id;
  }
  if (typeof version === "number") serverVersion = version;
  model = m;
  selectedId = null;
  refreshConflictFlags();
  render();
  fitView();
  render();
  syncModel();
  updateSummary();
  return true;
}

function exportModel() {
  const blob = new Blob([JSON.stringify(currentModel(), null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "fault-tree-model.json";
  a.click();
  URL.revokeObjectURL(a.href);
}

async function importModel(file) {
  if (!file) return;
  let m;
  try {
    m = JSON.parse(await file.text());
  } catch (e) {
    toast("JSON 导入失败：" + e.message, "error");
    return;
  }
  if (applyModel(m)) toast("模型已导入", "ok");
}

/* ----------------------------- 事件绑定 ----------------------------- */
function bindEvents() {
  /* 计算按钮 */
  document.querySelectorAll(".calc-btn").forEach(btn => {
    btn.addEventListener("click", () => calculate(btn.dataset.kind));
  });

  /* 工具栏 */
  $("btnDemo").onclick = async () => {
    try {
      const data = await api("/api/demo", { method: "POST" });
      applyModel(data.model, data.version);
      toast("示例故障树已载入", "ok");
    } catch (e) {
      if (!e || e.status !== 401) toast(e.message, "error");
    }
  };
  $("btnAutoLayout").onclick = autoLayout;
  $("btnAddMiddle").onclick = () => addNode("middle");
  $("btnAddBasic").onclick = () => addNode("basic");
  $("btnDeleteSelected").onclick = () => selectedId && deleteNode(selectedId);
  $("btnSaveJson").onclick = exportModel;
  $("btnExportImage").onclick = exportModelImage;
  $("btnExportResults").onclick = exportAllResults;
  $("btnExportAllResults").onclick = exportAllResults;
  $("fileModel").onchange = e => { importModel(e.target.files[0]); e.target.value = ""; };
  $("fileImage").onchange = e => { uploadImage(e.target.files[0]); e.target.value = ""; };
  $("btnSampleImage").onclick = async () => {
    try {
      const resp = await fetch("/static/sample_tree.png");
      const blob = await resp.blob();
      await uploadImage(new File([blob], "sample_tree.png", { type: "image/png" }));
    } catch (e) { addErrorCard("示例图片识别", e.message); }
  };
  $("btnClearResults").onclick = () => {
    resultRecords.length = 0;
    $("resultsContainer").innerHTML = '<div class="empty-result">点击上方计算按钮，结果将直接显示在这里（文本可复制）。</div>';
  };
  $("zoomIn").onclick = () => zoomAt(0.82);
  $("zoomOut").onclick = () => zoomAt(1.22);
  $("zoomFit").onclick = () => { fitView(); applyViewBox(); };

  /* 访问令牌（服务端启用 FTA_API_TOKEN 时使用） */
  if ($("authSubmit")) $("authSubmit").onclick = submitAuthToken;
  if ($("authCancel")) $("authCancel").onclick = () => { $("authModal").style.display = "none"; };
  if ($("authTokenInput")) {
    $("authTokenInput").addEventListener("keydown", e => { if (e.key === "Enter") submitAuthToken(); });
  }
  if ($("btnAuthToken")) {
    $("btnAuthToken").onclick = () => showAuthModal();
  }
  if ($("btnForgetToken")) {
    $("btnForgetToken").onclick = () => {
      setToken("");
      toast("已清除访问令牌", "ok");
      $("authModal").style.display = "none";
      location.reload();
    };
  }

  /* 右键菜单 */
  $("contextMenu").querySelectorAll("button").forEach(btn => {
    btn.addEventListener("click", () => {
      const id = selectedId;
      hideContextMenu();
      if (!id) return;
      const act = btn.dataset.act;
      if (act === "rename") renameNode(id);
      else if (act === "gate") toggleGate(id);
      else if (act === "addMiddle") { selectNode(id); addNode("middle"); }
      else if (act === "addBasic") { selectNode(id); addNode("basic"); }
      else if (act === "prob") openProbModal([id]);
      else if (act === "delete") deleteNode(id);
    });
  });

  /* 弹窗 */
  $("probSubmit").onclick = submitProbabilities;
  $("probCancel").onclick = () => { $("probModal").style.display = "none"; pendingCalc = null; };
  $("probModal").addEventListener("keydown", e => { if (e.key === "Enter") submitProbabilities(); });
  // renameSubmit 的点击处理在 renameNode() 打开弹窗时按当前节点绑定
  $("renameCancel").onclick = () => { $("renameModal").style.display = "none"; };
  $("btnRetryNet").onclick = () => location.reload();
  $("btnOpenProbModal").onclick = () => openProbModal(null);

  /* SVG 交互 */
  svg.addEventListener("pointerdown", onSvgPointerDown);
  svg.addEventListener("pointermove", onSvgPointerMove);
  svg.addEventListener("pointerup", onSvgPointerUp);
  svg.addEventListener("pointercancel", onSvgPointerUp);
  svg.addEventListener("wheel", e => {
    e.preventDefault();
    zoomAt(e.deltaY > 0 ? 1.08 : 0.92);
  }, { passive: false });
  svg.addEventListener("contextmenu", e => {
    const g = e.target.closest ? e.target.closest(".fta-node") : null;
    if (!g) return;
    e.preventDefault();
    selectNode(g.dataset.id);
    showContextMenu(e.clientX, e.clientY);
  });
  document.addEventListener("click", e => {
    if (!$("contextMenu").contains(e.target)) hideContextMenu();
  });
}

function showContextMenu(x, y) {
  const n = getNode(selectedId);
  const menu = $("contextMenu");
  Array.from(menu.querySelectorAll("button")).forEach(b => { b.style.display = ""; });
  if (!n) return;
  $("menuGate").style.display = (n.type !== "basic") ? "" : "none";
  $("menuGate").textContent = n.gate === "AND" ? "切换为或门(OR)" : "切换为与门(AND)";
  menu.querySelector('[data-act="prob"]').style.display = n.type === "basic" ? "" : "none";
  menu.querySelector('[data-act="addMiddle"]').style.display = n.type !== "basic" ? "" : "none";
  menu.querySelector('[data-act="addBasic"]').style.display = n.type !== "basic" ? "" : "none";
  menu.querySelector('[data-act="delete"]').style.display = n.type === "top" ? "none" : "";
  menu.style.display = "block";
  const mw = menu.offsetWidth || 200, mh = menu.offsetHeight || 250;
  menu.style.left = Math.min(x, window.innerWidth - mw - 8) + "px";
  menu.style.top = Math.min(y, window.innerHeight - mh - 8) + "px";
}

function hideContextMenu() { $("contextMenu").style.display = "none"; }

function findGateAtPoint(clientX, clientY) {
  let el = null;
  try { el = document.elementFromPoint(clientX, clientY); } catch (e) { /* 忽略 */ }
  const g = el && el.closest ? el.closest(".fta-node") : null;
  if (g) {
    const n = getNode(g.dataset.id);
    if (n && n.type !== "basic") return n.id;
    // 指针落在别的底事件上时，不应该把拖动节点挂到它附近的某个门下面。
    if (n && (!dragState || dragState.id !== n.id)) return null;
  }
  const p = svgPointFromClient(clientX, clientY);
  for (let i = model.nodes.length - 1; i >= 0; i--) {
    const n = model.nodes[i];
    if (n.type === "basic") continue;
    if (Math.abs(p.x - n.x) <= 70 && Math.abs(p.y - n.y) <= 60) return n.id;
  }
  return null;
}

function onSvgPointerDown(e) {
  const g = e.target.closest ? e.target.closest(".fta-node") : null;
  if (g) {
    const id = g.dataset.id;
    selectNode(id);
    const n = getNode(id);
    if (!n) return;
    const p = svgPointFromClient(e.clientX, e.clientY);
    const ids = selfAndDescendants(id);
    dragState = {
      type: "node",
      id,
      ids,
      start: { x: p.x, y: p.y },
      initial: ids.map(nid => {
        const item = getNode(nid);
        return { id: nid, x: item ? item.x : 0, y: item ? item.y : 0 };
      }),
      moved: false,
      dropTargetId: null,
    };
    cancelPendingRender();
    svg.setPointerCapture(e.pointerId);
  } else if (e.target.classList.contains("canvas-bg") || e.target === svg) {
    dragState = { type: "pan", startX: e.clientX, startY: e.clientY, vx: view.x, vy: view.y };
    svg.setPointerCapture(e.pointerId);
  }
}

function onSvgPointerMove(e) {
  if (!dragState) return;
  if (dragState.type === "node") {
    const root = getNode(dragState.id);
    const rootInitial = dragState.initial.find(x => x.id === dragState.id);
    if (!root || !rootInitial) return;
    const p = svgPointFromClient(e.clientX, e.clientY);
    let dx = p.x - dragState.start.x;
    let dy = p.y - dragState.start.y;
    let rootX = rootInitial.x + dx;
    let rootY = rootInitial.y + dy;

    // 与 FreeFta 一致：节点不能移到父节点上方，也不能超出左上边界。
    rootX = Math.max(50, rootX);
    rootY = Math.max(60, rootY);
    const parentId = getParentId(dragState.id);
    if (parentId) {
      const parent = getNode(parentId);
      if (parent) rootY = Math.max(rootY, parent.y + 120);
    }
    dx = rootX - rootInitial.x;
    dy = rootY - rootInitial.y;

    dragState.initial.forEach(item => {
      const node = getNode(item.id);
      if (node) { node.x = item.x + dx; node.y = item.y + dy; }
    });
    dragState.moved = dragState.moved || Math.abs(dx) > 1 || Math.abs(dy) > 1;

    let target = findGateAtPoint(e.clientX, e.clientY);
    const subtree = dragState.ids || selfAndDescendants(dragState.id);
    if (root.type === "top" || !target || target === dragState.id ||
        subtree.includes(target) || getParentId(dragState.id) === target) {
      target = null;
    }
    dragState.dropTargetId = target;
    // 每帧最多渲染一次；落点不变时只移动被拖动的子树（第 17 项）
    scheduleDragRender();
  } else if (dragState.type === "pan") {
    const r = svg.getBoundingClientRect();
    const dx = (e.clientX - dragState.startX) * view.w / r.width;
    const dy = (e.clientY - dragState.startY) * view.h / r.height;
    view.x = dragState.vx - dx;
    view.y = dragState.vy - dy;
    // 平移只改 viewBox，不重建 SVG 节点
    applyViewBox();
  }
}

function onSvgPointerUp(e) {
  cancelPendingRender();
  if (dragState && dragState.type === "node") {
    const id = dragState.id;
    const target = dragState.dropTargetId;
    const moved = dragState.moved;
    dragState = null;
    if (target) {
      if (!reparentNode(id, target) && moved) {
        render();
        syncModel();
        toast("节点位置已同步到计算模型", "ok");
      }
    } else if (moved) {
      render();
      syncModel();
      toast("节点位置已同步到计算模型", "ok");
    }
  }
  dragState = null;
  try { svg.releasePointerCapture(e.pointerId); } catch (err) { /* 忽略 */ }
}

/* ----------------------------- 启动 ----------------------------- */
(async function init() {
  bindEvents();
  if (location.protocol === "file:") {
    showNetError("检测到您是直接双击打开的网页文件（file://）。网页计算必须由 Python 后端提供服务。");
  }
  let health = null;
  try {
    health = await api("/api/health");
  } catch (e) {
    // api() 已经显示连接失败遮罩，这里不再重复弹 toast
    return;
  }
  if (health.recognizer && health.recognizer.available) {
    $("engineStatus").textContent = `AI 识图：${health.recognizer.engine} 就绪`;
    $("engineStatus").style.background = "rgba(34,197,94,.18)";
  } else {
    $("engineStatus").textContent = "AI 识图：本地引擎未安装（可配置 VLM_API_KEY 或 pip install rapidocr_onnxruntime）";
    $("engineStatus").style.background = "rgba(239,68,68,.22)";
  }
  if (health.limits && Number(health.limits.max_upload_mb) > 0) {
    maxUploadMb = Number(health.limits.max_upload_mb);
  }
  const authRequired = !!(health.auth && health.auth.required);
  if ($("btnAuthToken")) $("btnAuthToken").style.display = authRequired ? "" : "none";
  if (authRequired && !getToken()) {
    showAuthModal();
    return;
  }
  try {
    const data = await api("/api/model");
    applyModel(data.model, data.version);
  } catch (e) {
    if (!e || e.status !== 401) toast("加载模型失败：" + e.message, "error");
  }
})();
