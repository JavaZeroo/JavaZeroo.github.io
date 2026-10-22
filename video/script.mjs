// 「DeepSeek 注意力结构演进」视频的口播脚本，也是字幕、配音、渲染时间线的唯一来源。
// 每段对应一个页面里的 StepPlayer（`player` 是它的 id，`scene` 是 /video/<scene>/ 渲染页），frames[i] 是第 i 帧的口播。字幕按标点切成短句，配音读 `say` 替换后的文本。
// 口播只说倍数和结构上的数（头数、维度、条目数），精确的字节数留在画面上。

export const title = { sec: 3, text: 'DeepSeek 注意力结构演进', sub: 'MHA → GQA → MLA → DSA → CSA / HCA → CSA2', by: 'JavaZero' };
export const end = { sec: 5, text: 'blog.javazero.top', sub: '推导、代码与数字见博客' };

const intro = '/2026/10/22/llm-attention-kv-cache/';
const cmp = '/2026/09/23/deepseek-attention-structures/';
const v41 = '/2026/10/02/deepseek-v41-02-csa2/';

export const segments = [
  {
    id: 'attn', tag: '入门', chapter: '注意力的一步', page: intro, player: 'attn-step',
    frames: [
      'DeepSeek 从 V1 到 V4.1，注意力结构一共有六代。先看注意力在生成一个 token 时做了什么。每个 token 的隐藏向量分别乘三个矩阵，得到 query、key 和 value。当前 token 用自己的 query，去看前文所有 token 的 key 和 value。',
      '第一步是打分：query 和每个 key 做点积，再除以 √d，让分数的尺度不随维度变大。',
      '第二步，softmax 把分数变成权重。权重都是正数，加起来等于 1。',
      '第三步，按权重把 value 加起来，得到这个头的输出，维度和 value 相同。',
      '实际的模型有很多个头。每个头有自己的投影矩阵，各做一遍，再把输出拼起来，乘输出矩阵。',
    ],
  },
  {
    id: 'kv', tag: '入门', chapter: '为什么要缓存 K、V', page: intro, player: 'kv-why',
    frames: [
      '生成文本时，模型一次只出一个 token。第 t 步的 query，要和前面全部 t 个位置的 key、value 做注意力。',
      'key 和 value 只由各自位置的 token 算出，算过一次就不会再变。如果不存下来，每一步都要把前面的全部重算。',
      '所以把算好的 key、value 存起来，每一步只算新 token 的那一对，追加到末尾。这份缓存叫 KV cache。',
      '代价是 cache 随上下文长度线性增长。以 7B 模型为例，32 条 4K 长度的请求，cache 就是权重的四倍多。',
      '而且每一步都要把整个 cache 从显存读一遍，每读一个字节只做一次运算。H100 每读一个字节能做近三百次运算，算力大多闲着。所以生成一个 token 要多久，主要看要读多少字节。',
    ],
  },
  {
    id: 'knobs', tag: '入门', chapter: '五个量', page: intro, player: 'five-knobs',
    frames: [
      '把这两件事写成公式。KV cache 的大小，等于存的条目数，乘每条的大小、层数和每个数的字节数。计算量等于 query 头数乘维度，再乘看的条目数和层数。',
      '第一个能砍的量是 KV 头数：几个 query 头共用一组 K、V，cache 按比例变小，计算量不变。',
      '第二个是每条的维度：把 K、V 联合压成一条更短的向量再存。',
      '第三个是看的条目数：每个 query 只挑一部分条目做注意力，存储不变，计算变少。',
      '第四个是存的条目数：相邻几个 token 压成一条再存，存储和计算一起变小，代价是块内的细节被压掉。',
      '第五个是层数和字节：相邻几层共用一份 KV，或者把每个数从两个字节换成一个字节、半个字节。',
      '五个量是相乘的关系。DeepSeek 从 MHA 往后的五代，每一代主要砍其中一个。下面逐代看：每一代都从上一代那一层的算子图出发，一次改一处。',
    ],
  },
  {
    id: 'mha', tag: '第一代', chapter: 'MHA · DeepSeek-V1-7B', page: cmp, player: 'ds-mha',
    frames: [
      '第一代是 MHA，用在 DeepSeek V1 的 7B 模型上。当前 token 的隐藏向量乘三个投影矩阵，各得到 32 个头、每头 128 维的 q、k、v。',
      'q 和 k 加上旋转位置编码 RoPE，v 不加。',
      '新 token 的 k、v 追加进 cache。每一层的 cache 里，每个头都有自己的一份 K 和 V。',
      '算注意力时，每个头只读自己那一份 K、V。所以每生成一个 token，32 个头的 cache 都要完整读一遍。',
      '最后 32 个头的输出拼回来，乘输出投影。cache 的大小和每一步读的字节，都正比于 KV 头数。下一代先砍的就是它。',
    ],
  },
  {
    id: 'gqa', tag: '第二代', chapter: 'GQA · DeepSeek-V1-67B', page: cmp, player: 'ds-gqa',
    frames: [
      '第二代是 GQA，用在 V1 的 67B 模型上。67B 有 64 个 query 头、95 层。如果照 MHA 每个头各存一份 K、V，每个 token 的 cache 是 7B 的六倍多。',
      'GQA 是 Google 在 2023 年提出的方法：k、v 的投影只出 8 组，cache 和每一步读的字节都变成八分之一。可是 64 个 query 头要和 64 份 K 打分，头数对不上了。',
      '做法是读出 cache 以后，把 8 组 K、V 复制成 64 份，同组的 8 个 query 头读同一份。这只是计算时的展开，cache 里始终只有 8 组。',
    ],
  },
  {
    id: 'mla', tag: '第三代', chapter: 'MLA · DeepSeek-V2 / V3', page: cmp, player: 'ds-mla',
    frames: [
      '第三代是 MLA，从 V2 开始用，这里按 V3 的配置画。V3 有 128 个 query 头，每头 128 维。照 MHA 的做法，每个头各存一份 K 和 V。',
      '为了看清 K、V 怎么压缩，先把 RoPE 拿掉，后面再放回来。现在 q、k、v 都只是一次线性投影。',
      '第一处改动：k 的投影换成一个压缩矩阵，把隐藏向量压成 512 维的 latent，记作 c^KV，cache 只存它。用到时，每个头乘自己的上投影矩阵 W^UK，展开成 128 维的 k。',
      'v 也改成从同一条 c^KV 乘 W^UV 展开，v 的投影去掉。K、V 共用一条 latent，cache 变成原来的六十四分之一。这就是低秩联合压缩。',
      '接下来是推理时的优化。矩阵乘法满足结合律，可以先把 q 乘上 W^UK，得到 512 维的向量，直接和 c^KV 点积。于是 K 不用展开，W^UK 挪到了 query 一侧。',
      '加权求和也是线性的，可以先对 c^KV 加权求和，再乘 W^UV。于是 V 也不用展开，W^UV 挪到了注意力之后。现在 128 个头共用同一条 c^KV，推理时等价于所有头共用一份 K、V 的 MQA。',
      '现在把 RoPE 放回来。RoPE 的旋转矩阵随位置变化，夹在 q 和 W^UK 中间，就没法预先乘好。所以 c^KV 不加 RoPE，另出一个 64 维的 k^R 单独加 RoPE，所有头共用一份，和 c^KV 一起存。',
      'query 的每个头也对应多出 64 维的 q^R，加 RoPE 后和 k^R 点积。一个头的打分，是这两个点积之和。',
      '最后，q 的投影也拆成两段低秩矩阵，这一步不影响 cache，省的是训练时的激活。和每头各存 K、V 相比，MLA 的 cache 小了约五十七倍；但吸收以后每个头的点积是 576 维，计算并没有省。',
    ],
  },
  {
    id: 'dsa', tag: '第四代', chapter: 'DSA · DeepSeek-V3.2', page: cmp, player: 'ds-dsa',
    frames: [
      '第四代是 V3.2 的 DSA。主注意力还是 MLA，这里画成紧凑版。剩下的问题是每个 query 仍要看全部条目，上下文越长，计算越多。',
      'DSA 在旁边加了一个 lightning indexer。它是一套刻意做小的投影，key 每个 token 只存一份，全程 FP8，另存一份小 cache。',
      'indexer 给全部条目打分，用 ReLU 加权求和，不做 softmax，再取分数最高的 2048 条。它仍要扫全部条目，但很小，常数低。',
      '主注意力按下标取出这 2048 条，只在这些条目上算。一百万长度的上下文里，主注意力的计算降到原来的约五百分之一。cache 一个字节没省，反而多了 indexer 的 key。',
    ],
  },
  {
    id: 'csa', tag: '第五代', chapter: 'CSA · DeepSeek-V4', page: cmp, player: 'ds-csa',
    frames: [
      '第五代是 V4 的 CSA，从 V3.2 出发改。V3.2 的 cache 里，每个 token 仍然有一条。',
      '先回到 MLA 的 W^UK。推理时 query 先出 128 维，再乘 W^UK 变成 512 维，这两次矩阵乘本可以合成一次。V4 的 query 投影就是这样，每头直接出 512 维。',
      'query 不再经过 W^UK，RoPE 就能直接加在 512 维的末 64 维上，不用再单独存 k^R。cache 的每一条从 576 维降到 512 维。',
      'V 一侧同理，W^UV 并进输出投影。于是同一条 512 维向量，既当 K 做点积，又当 V 加权求和，这就是 K 等于 V。',
      'K 等于 V 有个副作用：V 的末 64 维也加过 RoPE，输出就带上了 key 的绝对位置。所以输出的末 64 维要再反向旋转回来。',
      '接下来开始减少存的条目数。压缩器把 8 个 token 加权求和成一条，步长为 4，相邻两条有重叠。存的条目数变成四分之一。',
      'indexer 的 key 也按同样的方式压缩，打分量跟着变成四分之一。V4-Pro 选 1024 条，覆盖 4096 个 token。',
      '压缩会丢掉块内的细节，所以最近 128 个 token 不压缩，走滑动窗口，和选中的条目进同一个 softmax。每个头还有一个可学习的 sink，只加在分母上。',
      '最后，128 个头每头 512 维，拼起来太宽，输出投影拆成分组的两段。只算主 KV，CSA 每个 token 每层的 cache 约是 MLA 的八分之一。',
    ],
  },
  {
    id: 'hca', tag: '第五代', chapter: 'HCA · DeepSeek-V4', page: cmp, player: 'ds-hca',
    frames: [
      'V4 里还有第二种层，叫 HCA。CSA 每 4 个 token 压一条，一百万长度的上下文还剩几十万条，所以要靠 indexer 挑选。',
      'HCA 把压缩率拉到 128，窗口不重叠，条目数变成 CSA 的三十二分之一。',
      '条目少到全部看一遍也算得起，indexer 整条去掉。每个 query 看全部压缩条目，再加 128 个滑窗 token。',
      '一条覆盖 128 个 token，分辨率低，只能粗读。所以 V4 让 CSA 和 HCA 按层交错：V4-Pro 的 61 层里，30 层 CSA，31 层 HCA。',
    ],
  },
  {
    id: 'csa2', tag: '第六代', chapter: 'CSA2 · DeepSeek-V4.1-Flash', page: v41, player: 'csa2-evo',
    frames: [
      '第六代是 V4.1-Flash 的 CSA2。它不再改单层的内部，而是看层与层之间。V4 里每一层都自己生成 KV，自己跑 indexer，自己挑条目。',
      '可这些层看的是同一段上下文。CSA2 让一组 6 层只由第一层生成 main KV，其余 5 层直接读它。',
      'indexer 的 key 由 main KV 投影得到。main KV 共用了，它也只剩一份。',
      '相邻层选中的条目高度相似，所以其余 5 层连挑选结果也直接复用，不跑 indexer，这叫 Reuse 模式。注意力权重仍由每层自己的 query 算。',
      '后面的 decoder 层共用同一份 KV。只选一次不够，每隔 4 层用自己的 indexer 重新挑一次，但不生成新的 KV，这叫 Reindex 模式。',
      '重新挑选时也不在全部条目里打分，只在前面留下的候选池里打，打分量降到原来的约六十四分之一。',
      '合起来，40 层里只有 4 层自己生成全局 KV，每个数还从 FP8 换成 FP4。每个 token 的 cache 约是 V4-Flash 的四分之一。',
    ],
  },
  {
    id: 'hero', tag: '总结', chapter: '1M 上下文要几张卡', page: cmp, player: 'dsattn-hero',
    frames: [
      '最后把六代放到同一个尺度上：一百万长度的上下文，KV cache 要几张 80 GB 的卡。V1-7B 用 MHA，要 6 张。',
      'GQA 的 67B 层数是 7B 的三倍多，cache 反而更小。',
      'MLA 第一次放进了一张卡。',
      'DSA 本身不省存储，这一步变小来自改用 FP8 存储。',
      'CSA 和 HCA 开始减少存的条目数，只剩一张卡的百分之四。',
      'CSA2 跨层共用，再按 FP4 存，不到一格。',
      '从 V1-67B 到 V4.1-Flash，cache 缩小了 437 倍。每一代砍的是不同的量，所以能一路乘下去：先是头数和维度，再是看的和存的条目数，最后跳出单层，跨层共享、按位压缩。推导和代码都在博客 blog.javazero.top。',
    ],
  },
];

// 配音读法：字幕照原文显示，送 TTS 前按这张表替换
export const say = {
  '√d': '根号 d',
  'W^UK': 'W U K', 'W^UV': 'W U V', 'c^KV': 'c K V', 'k^R': 'k R', 'q^R': 'q R',
  'V4.1-Flash': 'V 四点一 Flash', 'V4-Flash': 'V 四 Flash', 'V4-Pro': 'V 四 Pro', 'V1-7B': 'V 一 7B', 'V1-67B': 'V 一 67B', 'V3.2': 'V 三点二',
  'blog.javazero.top': 'blog 点 java zero 点 top',
};
