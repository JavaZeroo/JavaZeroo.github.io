// 切句、排时间线、写字幕。srt.mjs（按语速估计）和 tts.mjs（按配音实际时长）共用。
import { title, end, segments, say } from './script.mjs';

export const FPS = 30;
// 时间线（秒）：每段第一帧先留 first 让场景搭起来再开口，其余帧画面先动 pre 再开口；句间停 sent；
// 一帧在口播结束后再停 post，且不短于 minFrame（过渡和标记脉冲约 4.2 s 走完）；段与段之间停 segGap
export const T = { first: 1.0, pre: 0.5, sent: 0.3, post: 0.8, minFrame: 4.5, segGap: 0.6 };
const MAX = 22;          // 一条字幕的最大宽度：汉字算 1，ASCII 算 0.5
const RATE = 4.6;        // 估计语速，音节 / 秒

export const width = (s) => [...s].reduce((w, c) => w + (c.charCodeAt(0) < 0x2e80 ? 0.5 : 1), 0);
// 估计音节数：汉字一个一个读；数字按中文读法约 2n − 1 个音节；全大写缩写逐个字母；其余英文单词约 3 个字母一个音节
export const syllables = (s) => {
  let n = [...s].filter((c) => c.charCodeAt(0) >= 0x2e80 && !/[，。：；、？！（）「」]/.test(c)).length;
  for (const w of s.match(/[A-Za-z0-9.^√+-]+/g) ?? []) {
    if (/^\d+$/.test(w)) n += Math.min(2 * w.length - 1, 7);
    else if (/^[A-Z0-9^]+$/.test(w)) n += w.replace(/\^/g, '').length;
    else n += Math.max(1, Math.round(w.length / 3));
  }
  return n;
};

// 一帧的口播切成句（配音的单位），每句再按逗号、冒号切成字幕，贪心拼到不超过 MAX
export function sentences(text) {
  return (text.match(/[^。；？！]+[。；？！]?/g) ?? []).map((raw) => {
    const parts = [];
    let cur = '';
    for (const part of raw.match(/[^，：]+[，：]?/g) ?? []) {
      if (cur && width(cur + part) > MAX + 1) { parts.push(cur); cur = ''; }
      cur += part;
    }
    if (cur) parts.push(cur);
    const cues = parts.map((p) => ({ text: p.replace(/[，。；：、]+$/, '').replace(/[，；]/g, ' ').trim(), syl: syllables(p) }));
    return { raw, tts: ttsText(raw), cues, syl: cues.reduce((a, c) => a + c.syl, 0) };
  });
}
export function ttsText(raw) {
  let s = raw;
  for (const [k, v] of Object.entries(say).sort((a, b) => b[0].length - a[0].length)) s = s.split(k).join(v);
  return s;
}
export const estimate = (s) => s.syl / RATE;

// dur(sentence) 返回这一句配音的秒数
export function layout(dur) {
  let t = title.sec;
  const segs = segments.map((seg) => {
    const s0 = t;
    const frames = seg.frames.map((text, fi) => {
      const f0 = t, ss = sentences(text);
      let u = f0 + (fi === 0 ? T.first : T.pre);
      for (const s of ss) {
        s.start = u; s.sec = dur(s);
        let c0 = u;
        for (const c of s.cues) { c.start = c0; c0 += (s.sec * c.syl) / s.syl; c.end = c0; }
        u += s.sec + T.sent;
      }
      // 每句最后一条字幕多留一会儿，但不压到下一句
      ss.forEach((s, i) => { const last = s.cues[s.cues.length - 1]; last.end = Math.min(last.end + 0.25, (ss[i + 1]?.start ?? Infinity) - 0.02); });
      t = Math.max(u - T.sent + T.post, f0 + T.minFrame);
      return { frame: fi, start: f0, sec: t - f0, sentences: ss };
    });
    t += T.segGap;
    return { id: seg.id, tag: seg.tag, chapter: seg.chapter, page: seg.page, player: seg.player, start: s0, sec: t - s0, frames };
  });
  return { fps: FPS, title: { ...title, start: 0 }, segments: segs, end: { ...end, start: t }, total: t + end.sec };
}

const ts = (t) => {
  const ms = Math.round(t * 1000), h = Math.floor(ms / 3.6e6), m = Math.floor(ms / 6e4) % 60, s = Math.floor(ms / 1000) % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')},${String(ms % 1000).padStart(3, '0')}`;
};
export const allCues = (tl) => tl.segments.flatMap((s) => s.frames.flatMap((f) => f.sentences.flatMap((x) => x.cues)));
export const srt = (tl) => allCues(tl).map((c, i) => `${i + 1}\n${ts(c.start)} --> ${ts(c.end)}\n${c.text}\n`).join('\n');

export function report(tl) {
  const fmt = (x) => `${Math.floor(x / 60)}:${String(Math.round(x % 60)).padStart(2, '0')}`;
  for (const s of tl.segments) console.log(`${s.id.padEnd(6)} ${fmt(s.start)} 起  ${s.sec.toFixed(0).padStart(3)} s  ${s.frames.length} 帧`);
  const cs = allCues(tl);
  console.log(`共 ${fmt(tl.total)}，${cs.length} 条字幕，最宽一条 ${Math.max(...cs.map((c) => width(c.text)))}`);
}
