import fs from 'node:fs';
import path from 'node:path';

const URL = 'https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip';
const OUT = 'D:/deepseek haness work/bearing-fault-system/data/raw/femto-bearing.zip';

fs.mkdirSync(path.dirname(OUT), { recursive: true });

let have = 0;
try { have = fs.statSync(OUT).size; } catch { have = 0; }

const headers = {};
if (have > 0) headers.range = `bytes=${have}-`;

console.log(`[dl] start  already=${(have / 1048576).toFixed(1)} MB`);
const t0 = Date.now();
const res = await fetch(URL, { headers });

if (!res.ok && res.status !== 206) {
  console.error('[dl] HTTP', res.status, res.statusText);
  process.exit(1);
}

// 总大小：206 时在 content-range 里
let total = have;
const cr = res.headers.get('content-range');
if (cr) total = Number(cr.split('/').pop());
else if (res.headers.get('content-length')) total = Number(res.headers.get('content-length'));

if (total <= have) {
  console.log(`[dl] already complete: ${(have / 1048576).toFixed(1)} MB`);
  process.exit(0);
}

const ws = fs.createWriteStream(OUT, { flags: have > 0 ? 'a' : 'w' });
let got = have;
let lastReport = Date.now();

for await (const chunk of res.body) {
  ws.write(chunk);
  got += chunk.length;
  const now = Date.now();
  if (now - lastReport > 15000) {
    const dt = (now - t0) / 1000;
    const speed = (got - have) / 1048576 / dt;
    const pct = ((got / total) * 100).toFixed(1);
    const eta = ((total - got) / 1048576) / Math.max(speed, 0.01) / 60;
    console.log(`[dl] ${pct}%  ${(got / 1048576).toFixed(1)}/${(total / 1048576).toFixed(1)} MB  ${speed.toFixed(2)} MB/s  ETA ${eta.toFixed(1)} min`);
    lastReport = now;
  }
}
ws.end();
await new Promise((r) => ws.on('close', r));

const size = fs.statSync(OUT).size;
console.log(`[dl] DONE ${(size / 1048576).toFixed(1)} MB  expected ${(total / 1048576).toFixed(1)} MB  match=${size === total}`);
