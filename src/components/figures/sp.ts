// StepPlayer 场景共用的小工具：批量生成状态表、确定性的「随机」向量。
type ElState = 'on' | 'dim' | 'hide';

export const range = (n: number) => [...Array(n).keys()];

/** 同一组编号元素 `${prefix}0` … `${prefix}${n - 1}` 统一设成一个状态。 */
export const group = (prefix: string, n: number, st: ElState): Record<string, ElState> =>
  Object.fromEntries(range(n).map((j) => [`${prefix}${j}`, st]));

/** 一组编号元素里只有第 i 个是 on，其余是 rest。 */
export const only = (prefix: string, n: number, i: number, rest: ElState = 'hide'): Record<string, ElState> =>
  Object.fromEntries(range(n).map((j) => [`${prefix}${j}`, j === i ? 'on' : rest]));

/** 一批 id 统一设成一个状态。 */
export const set = (ids: string[], st: ElState): Record<string, ElState> => Object.fromEntries(ids.map((id) => [id, st]));

/** 固定种子的伪随机数，[0, 1)。画「看起来随机」的向量用，每次构建结果一样。 */
export const rng = (seed: number) => () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);

/** 长度 n 的向量，分量在 [lo, hi) 里，用来控制格子的深浅。 */
export const vec = (r: () => number, n: number, lo = 0.15, hi = 1) => range(n).map(() => lo + (hi - lo) * r());

export const softmax = (s: number[]) => { const e = s.map((x) => Math.exp(x)); const z = e.reduce((a, b) => a + b, 0); return e.map((x) => x / z); };
