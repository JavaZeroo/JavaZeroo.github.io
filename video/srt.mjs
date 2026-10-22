// 不合成配音、按估计语速出一份字幕，给审脚本用。写 video/out/narration.srt 和 timeline.json。用法：node video/srt.mjs
import { mkdirSync, writeFileSync } from 'node:fs';
import { layout, estimate, srt, report } from './lib.mjs';

const tl = layout(estimate);
mkdirSync(new URL('./out/', import.meta.url), { recursive: true });
writeFileSync(new URL('./out/narration.srt', import.meta.url), srt(tl));
writeFileSync(new URL('./out/timeline.json', import.meta.url), JSON.stringify(tl, null, 2));
report(tl);
