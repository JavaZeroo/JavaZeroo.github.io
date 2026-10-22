// OpScene 算子图的三条竖向道：左 query、中 KV、右 V 或 indexer。宽 148，跨两道 314，跨三道 480。
export const L1 = 10, L2 = 176, L3 = 342, W = 148;
export const C1 = L1 + W / 2, C2 = L2 + W / 2, C3 = L3 + W / 2;
export const W2 = L3 + W - L2, W3 = L3 + W - L1;
