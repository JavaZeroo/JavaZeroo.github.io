// 按 timeline.json 逐帧截 /video/<段>/ 渲染页，管道喂给 ffmpeg，再和 narration.wav 合成 out/deepseek-attention.mp4，另存封面 cover.jpg。
// 过渡是确定性的：切到一帧后暂停页面上所有动画，每个视频帧把它们拨到对应时刻再截图；动画走完以后只在字幕变化时重截。
// 先 `VIDEO=1 npm run build`，再 `cd video && node tts.mjs && node render.mjs`。只看某几段：node render.mjs mla csa（不带声音）。
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve, extname, sep } from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import ffmpeg from 'ffmpeg-static';
import { chromium } from '../node_modules/playwright/index.mjs';

const out = new URL('./out/', import.meta.url).pathname;
const tl = JSON.parse(readFileSync(`${out}timeline.json`, 'utf8'));
const only = process.argv.slice(2), FPS = tl.fps, FADE = 0.3;

// 本地起一个静态服务读 dist/
const root = resolve(new URL('../dist/', import.meta.url).pathname);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.png': 'image/png' };
const server = createServer(async (req, res) => {
  try {
    let file = resolve(root, `.${decodeURIComponent(new URL(req.url, 'http://x').pathname)}`);
    if (file !== root && !file.startsWith(root + sep)) { res.writeHead(403).end(); return; }
    if ((await stat(file)).isDirectory()) file = resolve(file, 'index.html');
    res.setHeader('Content-Type', types[extname(file)] ?? 'application/octet-stream');
    res.end(await readFile(file));
  } catch { res.writeHead(404).end(); }
});
await new Promise((ok) => server.listen(0, '127.0.0.1', ok));
const base = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch();
const page = await (await browser.newContext({ viewport: { width: 1920, height: 1080 }, colorScheme: 'dark' })).newPage();
const errors = []; page.on('pageerror', (e) => errors.push(e.message));

const name = only.length ? `preview-${only.join('-')}` : 'video';
const enc = spawn(ffmpeg, ['-y', '-v', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(FPS), '-i', '-',
  '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-r', String(FPS), `${out}${name}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
let n = 0;
const write = async (buf) => { if (!enc.stdin.write(buf)) await new Promise((r) => enc.stdin.once('drain', r)); n++; };
const shot = () => page.screenshot({ type: 'jpeg', quality: 92 });
const open = async (path) => {
  await page.goto(`${base}${path}`, { waitUntil: 'load' });
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(500);
};
// 字幕与淡入淡出：按全局时刻算，块是片头、各段、片尾
const cues = tl.segments.flatMap((s) => s.frames.flatMap((f) => f.sentences.flatMap((x) => x.cues)));
const cueAt = (t) => cues.find((c) => t >= c.start && t < c.end)?.text ?? '';
const fade = (t, b0, b1) => Math.max(0, Math.min(1, (t - b0) / FADE, (b1 - t) / FADE));

// 一段静止画面（片头片尾）：只在透明度变化时重截
async function still(b0, b1) {
  let last = null, key = '';
  for (let k = Math.round(b0 * FPS); k < Math.round(b1 * FPS); k++) {
    const o = fade(k / FPS, b0, b1).toFixed(2);
    if (o !== key) { await page.evaluate((x) => { document.body.style.opacity = x; }, o); last = await shot(); key = o; }
    await write(last);
  }
}
async function card(c, b0) {
  await open('/video/card/');
  await page.evaluate((c) => {
    document.getElementById('c-title').textContent = c.text;
    document.getElementById('c-sub').textContent = c.sub;
    document.getElementById('c-by').textContent = c.by ?? '';
  }, c);
  await still(b0, b0 + c.sec);
}

async function segment(seg) {
  await open(`/video/${seg.id}/`);
  const b0 = seg.start, b1 = seg.start + seg.sec;
  await page.evaluate((t) => { document.getElementById('ch').textContent = t; }, `${seg.tag} · ${seg.chapter}`);
  for (const f of seg.frames) {
    // 第 0 帧用「重放」从空白搭起来，其余帧点步骤按钮；然后暂停全部动画，记下最晚结束的时刻
    const endMs = await page.evaluate(async ({ id, i, total }) => {
      const sp = document.querySelector(`[data-stepplayer="${id}"]`);
      document.getElementById('sn').textContent = `${i + 1} / ${total}`;
      sp.querySelector(i === 0 ? '[data-replay]' : `[data-goto="${i}"]`).click();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const as = document.getAnimations();
      as.forEach((a) => a.pause());
      window.__as = as;
      return Math.max(0, ...as.map((a) => a.effect.getComputedTiming().endTime));
    }, { id: seg.player, i: f.frame, total: seg.frames.length });
    let last = null, key = '';
    const f1 = f.start + f.sec + (f.frame === seg.frames.length - 1 ? b1 - (f.start + f.sec) : 0);
    for (let k = Math.round(f.start * FPS); k < Math.round(f1 * FPS); k++) {
      const t = k / FPS, ms = (t - f.start) * 1000, moving = ms <= endMs + 1000 / FPS;
      const sub = cueAt(t), o = fade(t, b0, b1).toFixed(2), nk = `${sub}|${o}`;
      if (moving || nk !== key) {
        await page.evaluate(({ ms, sub, o, moving }) => {
          if (moving) window.__as.forEach((a) => { a.currentTime = ms; });
          document.getElementById('sub').textContent = sub;
          document.body.style.opacity = o;
        }, { ms, sub, o, moving });
        last = await shot(); key = nk;
      }
      await write(last);
    }
  }
}

const t0 = Date.now();
if (!only.length) {
  await card(tl.title, 0);
  writeFileSync(`${out}cover.jpg`, await (async () => { await page.evaluate(() => { document.body.style.opacity = '1'; }); return shot(); })());
}
for (const seg of tl.segments) {
  if (only.length && !only.includes(seg.id)) continue;
  await segment(seg);
  console.log(`${seg.id} 完成，已写 ${n} 帧，${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
if (!only.length) await card(tl.end, tl.end.start);
enc.stdin.end();
await new Promise((ok) => enc.on('close', ok));
await browser.close(); server.close();
if (errors.length) console.log('页面报错：', errors);

if (!only.length) {
  const r = spawnSync(ffmpeg, ['-y', '-v', 'error', '-i', `${out}video.mp4`, '-i', `${out}narration.wav`, '-c:v', 'copy', '-af', 'loudnorm=I=-16:TP=-1.5:LRA=11', '-ar', '48000', '-c:a', 'aac', '-b:a', '160k',
    '-shortest', '-movflags', '+faststart', `${out}deepseek-attention.mp4`], { stdio: 'inherit' });
  if (r.status !== 0) process.exit(1);
  console.log(`写好 out/deepseek-attention.mp4：${n} 帧，${(n / FPS).toFixed(1)} s（时间线 ${tl.total.toFixed(1)} s）`);
}
