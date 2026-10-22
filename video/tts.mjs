// 逐句合成配音（msedge-tts，云希 +5%），按实际时长排时间线，写 video/out/ 下的 narration.wav、narration.srt、timeline.json。
// 每句音频按「声音 + 语速 + 文本」缓存在 out/tts/，改了哪句只重合成哪句。用法：cd video && node tts.mjs
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, mkdirSync, writeFileSync, renameSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { MsEdgeTTS, OUTPUT_FORMAT } from 'msedge-tts';
import ffmpeg from 'ffmpeg-static';
import { layout, sentences, srt, report } from './lib.mjs';
import { segments } from './script.mjs';

const VOICE = 'zh-CN-YunxiNeural', RATE = '+5%', SR = 24000;
const out = new URL('./out/', import.meta.url).pathname, dir = `${out}tts/`;
mkdirSync(dir, { recursive: true });
const key = (s) => createHash('sha1').update(`${VOICE}|${RATE}|${s.tts}`).digest('hex').slice(0, 16);

// 1. 合成缺的句子
const all = segments.flatMap((seg) => seg.frames.flatMap(sentences));
const todo = [...new Map(all.filter((s) => !existsSync(`${dir}${key(s)}.mp3`)).map((s) => [key(s), s])).values()];
if (todo.length) {
  const connect = async () => { const c = new MsEdgeTTS(); await c.setMetadata(VOICE, OUTPUT_FORMAT.AUDIO_24KHZ_96KBITRATE_MONO_MP3); return c; };
  let tts = await connect();
  for (const [i, s] of todo.entries()) {
    for (let k = 0; ; k++) {
      try {
        const f = `${dir}${key(s)}.mp3`, tmp = `${f}.part`;
        const { audioStream } = tts.toStream(s.tts, { rate: RATE });
        const ws = createWriteStream(tmp);
        audioStream.pipe(ws);
        await new Promise((ok, bad) => { ws.on('finish', ok); audioStream.on('error', bad); });
        renameSync(tmp, f);
        break;
      } catch (e) {
        if (k === 2) throw e;
        await new Promise((r) => setTimeout(r, 2000));
        try { tts.close(); } catch {}
        tts = await connect();
      }
    }
    process.stdout.write(`\r合成 ${i + 1}/${todo.length}`);
  }
  tts.close();
  console.log();
}

// 2. 解码成 PCM，切掉首尾静音
const pcm = new Map();
const decode = (s) => {
  const k = key(s);
  if (pcm.has(k)) return pcm.get(k);
  const r = spawnSync(ffmpeg, ['-v', 'error', '-i', `${dir}${k}.mp3`, '-f', 's16le', '-ac', '1', '-ar', String(SR), '-'], { maxBuffer: 1 << 28 });
  if (r.status !== 0) throw new Error(r.stderr.toString());
  const a = new Int16Array(r.stdout.buffer, r.stdout.byteOffset, r.stdout.length >> 1);
  let i = 0, j = a.length - 1;
  while (i < j && Math.abs(a[i]) < 400) i++;
  while (j > i && Math.abs(a[j]) < 400) j--;
  const pad = Math.round(SR * 0.03), clip = a.slice(Math.max(0, i - pad), Math.min(a.length, j + pad));
  pcm.set(k, clip);
  return clip;
};

// 3. 排时间线，把每句放到它的起点
const tl = layout((s) => decode(s).length / SR);
const wav = new Int16Array(Math.ceil(tl.total * SR));
for (const seg of tl.segments) for (const f of seg.frames) for (const s of f.sentences) {
  s.audio = key(s);
  wav.set(decode(s), Math.round(s.start * SR));
}
const head = Buffer.alloc(44);
head.write('RIFF', 0); head.writeUInt32LE(36 + wav.byteLength, 4); head.write('WAVEfmt ', 8);
head.writeUInt32LE(16, 16); head.writeUInt16LE(1, 20); head.writeUInt16LE(1, 22); head.writeUInt32LE(SR, 24);
head.writeUInt32LE(SR * 2, 28); head.writeUInt16LE(2, 32); head.writeUInt16LE(16, 34); head.write('data', 36); head.writeUInt32LE(wav.byteLength, 40);
writeFileSync(`${out}narration.wav`, Buffer.concat([head, Buffer.from(wav.buffer)]));
writeFileSync(`${out}narration.srt`, srt(tl));
writeFileSync(`${out}timeline.json`, JSON.stringify(tl, null, 2));
report(tl);
