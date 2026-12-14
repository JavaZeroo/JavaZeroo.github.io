# Dependency check for the revised mm PLAN.
# posts: name -> (part, order, batch, [mm prereqs], [llm planned prereqs with box host])
P = {}
def add(name, part, order, batch, pre, llm=()):
    P[name] = dict(part=part, order=order, batch=batch, pre=list(pre), llm=list(llm))

# planned llm posts -> host post of the recap box (None = link only to published model post)
BOX = {
    'llm-rope': 'native-resolution-vit',
    'llm-rope-ext': 'mrope',              # PI / YaRN paragraph of llm-rope
    'llm-flash-attention': 'native-resolution-vit',
    'llm-inference-compute': 'image-cost',
    'llm-packing-loss': 'sequence-loss-packing',
    'llm-packing-loss-global': 'loss-normalization',
    'llm-grpo': 'rl-question-filtering',
    'llm-dpo': 'hallucination',
    'llm-pd-disaggregation': 'epd',
    'llm-scaling-law': 'native-multimodal',
    'llm-norm-residual': 'ar-image-gen',
    'llm-moe': None,
    'llm-speculative-decoding': None,
}

# ch1
add('series-intro', 1, 0, 'B1', [])
add('image-tokens', 1, 1, 'B1', [])
add('image-cost', 1, 2, 'B1', ['image-tokens'], ['llm-inference-compute'])
add('native-resolution-vit', 1, 3, 'B1', ['image-tokens', 'image-cost'], ['llm-rope', 'llm-flash-attention'])
add('contrastive-encoder', 1, 4, 'B2', ['native-resolution-vit'])
add('encoder-blind-spots', 1, 5, 'B2', ['contrastive-encoder', 'native-resolution-vit'])
add('audio-tokens', 1, 6, 'B1', ['image-tokens'])
# ch2
add('connector', 2, 0, 'B1', ['image-tokens'])
add('input-sequence', 2, 1, 'B1', ['image-tokens', 'connector'])
add('fusion-entry', 2, 2, 'B2', ['connector', 'input-sequence', 'image-cost'], ['llm-inference-compute', 'llm-moe'])
add('mrope', 2, 3, 'B1', ['native-resolution-vit', 'input-sequence'], ['llm-rope', 'llm-rope-ext'])
add('native-multimodal', 2, 4, 'B2', ['connector', 'fusion-entry'], ['llm-scaling-law'])
# ch3
add('sequence-loss-packing', 3, 0, 'B1', ['image-tokens', 'input-sequence', 'mrope'], ['llm-packing-loss', 'llm-flash-attention'])
add('loss-normalization', 3, 1, 'B2', ['sequence-loss-packing'], ['llm-packing-loss-global'])
add('training-stages', 3, 2, 'B2', ['connector', 'fusion-entry', 'native-multimodal', 'sequence-loss-packing', 'mrope'], ['llm-rope-ext'])
add('keep-text', 3, 3, 'B2', ['training-stages', 'native-multimodal'])
add('vlm-data', 3, 4, 'B3', ['training-stages', 'contrastive-encoder'])
add('vlm-eval', 3, 5, 'B2', ['image-tokens'])
# ch4
add('video-tokens', 4, 0, 'B2', ['image-tokens'])
add('video-time', 4, 1, 'B2', ['mrope', 'video-tokens', 'audio-tokens'])
add('visual-token-compression', 4, 2, 'B3', ['video-tokens', 'connector', 'image-cost'], ['llm-flash-attention'])
add('long-streaming-video', 4, 3, 'B4', ['video-tokens', 'visual-token-compression', 'image-cost', 'mrope'], ['llm-inference-compute', 'llm-rope-ext'])
# ch5
add('coordinates', 5, 0, 'B3', ['image-tokens'])
add('doc-parsing', 5, 1, 'B3', ['coordinates', 'native-resolution-vit'], ['llm-speculative-decoding'])
add('visual-text-compression', 5, 2, 'B3', ['image-tokens', 'image-cost', 'doc-parsing'], ['llm-inference-compute'])
add('visual-retrieval', 5, 3, 'B4', ['contrastive-encoder', 'doc-parsing'])
add('gui-agent-step', 5, 4, 'B3', ['coordinates', 'image-tokens', 'image-cost'], ['llm-inference-compute'])
# ch6
add('rl-question-filtering', 6, 0, 'B3', ['vlm-eval'], ['llm-grpo'])
add('rl-visual-rewards', 6, 1, 'B3', ['coordinates', 'rl-question-filtering'])
add('hallucination', 6, 2, 'B3', ['vlm-eval'], ['llm-dpo'])
add('rl-cot-less-seeing', 6, 3, 'B3', ['rl-question-filtering', 'hallucination', 'video-tokens'])
add('thinking-with-images', 6, 4, 'B3', ['image-tokens', 'sequence-loss-packing', 'rl-question-filtering'])
add('rl-recipes', 6, 5, 'B4', ['training-stages', 'vlm-eval', 'rl-question-filtering', 'rl-visual-rewards', 'hallucination', 'rl-cot-less-seeing', 'thinking-with-images'])
add('gui-agent-training', 6, 6, 'B4', ['gui-agent-step', 'thinking-with-images', 'rl-question-filtering'])
# ch7
add('rvq-codec', 7, 0, 'B1', ['audio-tokens'])
add('speech-semantic-tokens', 7, 1, 'B2', ['rvq-codec'])
add('multicodebook-generation', 7, 2, 'B1', ['rvq-codec'], ['llm-speculative-decoding'])
add('speech-detokenize', 7, 3, 'B2', ['multicodebook-generation'])
add('thinker-talker', 7, 4, 'B2', ['audio-tokens', 'multicodebook-generation'], ['llm-moe', 'llm-inference-compute'])
add('omni-latency', 7, 5, 'B2', ['audio-tokens', 'multicodebook-generation', 'speech-detokenize', 'thinker-talker'], ['llm-inference-compute'])
add('text-speech-timeline', 7, 6, 'B3', ['thinker-talker', 'speech-semantic-tokens'])
add('full-duplex', 7, 7, 'B3', ['omni-latency', 'text-speech-timeline', 'multicodebook-generation'])
add('speech-lm-training', 7, 8, 'B3', ['speech-semantic-tokens', 'multicodebook-generation', 'thinker-talker', 'text-speech-timeline'])
# ch8
add('vllm-media-path', 8, 0, 'B2', ['image-cost', 'input-sequence', 'video-tokens', 'fusion-entry'], ['llm-inference-compute'])
add('epd', 8, 1, 'B2', ['image-cost', 'vllm-media-path', 'fusion-entry'], ['llm-pd-disaggregation'])
add('omni-serving', 8, 2, 'B3', ['omni-latency', 'thinker-talker'])
add('encoder-placement', 8, 3, 'B3', ['image-cost'])
add('load-balance', 8, 4, 'B3', ['image-cost', 'sequence-loss-packing', 'loss-normalization'])
# ch9
add('diffusion-basics', 9, 0, 'B1', [])
add('gen-tokenizer', 9, 1, 'B4', ['rvq-codec', 'contrastive-encoder'])
add('gen-latent', 9, 2, 'B4', ['diffusion-basics', 'gen-tokenizer'])
add('dit', 9, 3, 'B4', ['diffusion-basics', 'gen-latent', 'mrope', 'image-tokens'])
add('video-gen', 9, 4, 'B4', ['dit'])
add('ar-image-gen', 9, 5, 'B4', ['gen-tokenizer', 'diffusion-basics', 'dit', 'multicodebook-generation', 'native-multimodal'], ['llm-norm-residual', 'llm-inference-compute'])
add('diffusion-in-llm', 9, 6, 'B4', ['diffusion-basics', 'gen-latent', 'fusion-entry', 'native-multimodal', 'ar-image-gen'])
add('flow-grpo', 9, 7, 'B4', ['diffusion-basics', 'rl-question-filtering'], ['llm-grpo'])
add('vla-actions', 9, 8, 'B4', ['diffusion-basics', 'diffusion-in-llm', 'coordinates', 'rvq-codec'])
add('unified-design-space', 9, 9, 'B4', ['gen-tokenizer', 'gen-latent', 'ar-image-gen', 'diffusion-in-llm', 'native-multimodal', 'fusion-entry'])
# ch10
add('landscape', 10, 0, 'B4', ['series-intro', 'image-tokens', 'image-cost', 'connector', 'mrope', 'native-multimodal', 'video-time', 'thinker-talker', 'unified-design-space'])

BORD = {'B1': 1, 'B2': 2, 'B3': 3, 'B4': 4}

def eff_pre(n):
    """mm prereqs plus box hosts of planned llm prereqs."""
    s = set(P[n]['pre'])
    for l in P[n]['llm']:
        h = BOX[l]
        if h and h != n:
            s.add(h)
    return s

err = 0
for n, v in P.items():
    for q in eff_pre(n):
        if q not in P:
            print('UNKNOWN', n, q); err += 1; continue
        if BORD[P[q]['batch']] > BORD[v['batch']]:
            print('BATCH INVERSION', n, v['batch'], '<-', q, P[q]['batch']); err += 1
        if (P[q]['part'], P[q]['order']) > (v['part'], v['order']):
            print('FORWARD PREREQ (chapter order)', n, '<-', q); err += 1
print('posts', len(P), 'batches', {b: sum(1 for v in P.values() if v['batch'] == b) for b in BORD})
print('parts', {p: sum(1 for v in P.values() if v['part'] == p) for p in range(1, 11)})

# Reading paths. item = name or (name, 'partial') ; partial nodes are not checked for their own prereqs
PATHS = {
 'VLM': ['series-intro', 'image-tokens', 'image-cost', 'native-resolution-vit', 'contrastive-encoder', 'encoder-blind-spots',
         'connector', 'input-sequence', 'fusion-entry', 'mrope', 'native-multimodal', 'sequence-loss-packing',
         'loss-normalization', 'training-stages', 'keep-text', 'vlm-data', 'vlm-eval', 'coordinates',
         ('video-tokens', 'p'), 'visual-token-compression'],
 'VLM-video': ['image-tokens', 'image-cost', 'native-resolution-vit', 'connector', 'input-sequence', 'mrope', 'video-tokens',
               ('audio-tokens', 'p'), 'video-time', 'visual-token-compression', 'long-streaming-video'],
 'VLM-doc': ['image-tokens', 'image-cost', 'native-resolution-vit', 'coordinates', 'doc-parsing', 'visual-text-compression'],
 'VLM-halluc': ['image-tokens', 'vlm-eval', 'hallucination'],
 'speech': ['series-intro', ('image-tokens', 'p'), ('image-cost', 'p'), 'audio-tokens', 'rvq-codec', 'speech-semantic-tokens',
            'multicodebook-generation', 'speech-detokenize', 'thinker-talker', 'omni-latency', 'text-speech-timeline',
            'full-duplex', 'speech-lm-training', 'omni-serving'],
 'speech-tmrope': [('image-tokens', 'p'), ('connector', 'p'), ('native-resolution-vit', 'p'), 'input-sequence', 'mrope', 'video-tokens', ('video-time', 'p')],
 'systems': ['series-intro', 'image-tokens', 'image-cost', ('connector', 'p'), 'input-sequence', ('fusion-entry', 'p'),
             ('video-tokens', 'p'), 'vllm-media-path', 'epd', ('native-resolution-vit', 'p'), ('mrope', 'p'),
             'sequence-loss-packing', 'loss-normalization', 'encoder-placement', 'load-balance'],
 'systems-omni': ['image-tokens', 'image-cost', 'audio-tokens', ('rvq-codec', 'p'), 'multicodebook-generation', 'speech-detokenize',
                  'thinker-talker', 'omni-latency', 'omni-serving'],
 'RL': ['series-intro', 'image-tokens', ('image-cost', 'p'), 'connector', 'input-sequence', ('native-resolution-vit', 'p'), ('mrope', 'p'),
        ('sequence-loss-packing', 'p'), 'vlm-eval', 'coordinates', 'rl-question-filtering', 'rl-visual-rewards', 'hallucination',
        'video-tokens', 'rl-cot-less-seeing', 'thinking-with-images', ('training-stages', 'p'), 'rl-recipes',
        'gui-agent-step', 'gui-agent-training'],
 'gen': ['series-intro', 'image-tokens', 'image-cost', 'native-resolution-vit', 'contrastive-encoder', 'connector', 'input-sequence',
         ('fusion-entry', 'p'), 'mrope', 'native-multimodal', ('rvq-codec', 'p'), ('multicodebook-generation', 'p'), 'diffusion-basics',
         'gen-tokenizer', 'gen-latent', 'dit', 'video-gen', 'ar-image-gen', 'diffusion-in-llm', ('rl-question-filtering', 'p'),
         'flow-grpo', ('coordinates', 'p'), 'vla-actions', 'unified-design-space'],
 'docs-gui': ['image-tokens', ('image-cost', 'p'), 'native-resolution-vit', 'contrastive-encoder', 'encoder-blind-spots', 'coordinates',
              ('vlm-data', 'p'), 'doc-parsing', 'visual-text-compression', ('vlm-eval', 'p'), 'visual-retrieval', 'gui-agent-step',
              ('rl-question-filtering', 'p'), 'connector', 'input-sequence', ('sequence-loss-packing', 'p'), 'thinking-with-images',
              'gui-agent-training'],
}
for pname, path in PATHS.items():
    seen = set()
    for it in path:
        n, partial = (it if isinstance(it, tuple) else (it, None))
        if n not in P:
            print('PATH', pname, 'unknown', n); err += 1; continue
        if not partial:
            miss = [q for q in eff_pre(n) if q not in seen]
            # series-intro is never a hard prereq for content
            miss = [q for q in miss if q != 'series-intro']
            if miss:
                print('PATH', pname, n, 'missing', miss); err += 1
        seen.add(n)
print('errors', err)
