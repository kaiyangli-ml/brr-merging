"""FlexMerge grouping baseline (Dhasade et al.): greedy merging of the most similar groups per block until the storage
target of K backbones is reached (FlexMerge Eq. 1; the official 'single' option = complete linkage, i.e. the score of a merged
group is the MINIMUM pairwise cosine). Blocks are the modules of the Hugging Face CLIP vision model (53 for ViT-B/32, 101 for
ViT-L/14): every transformer sub-module (self_attn, mlp, layer_norm1, layer_norm2 of each layer), the embeddings and the
pre/post LayerNorms. Similarity = cosine between two experts' task vectors restricted to the block. Block cost = its fp32 bytes.

  python -m brr.flexmerge --bb b32 --K 5 10 20 --out configs/my_fm.json     # GPU: block cosines from the 100 experts
  python -m brr.flexmerge --bb b32 --K 10 --check configs/arms_flexmerge.json
The frozen groupings used in the paper are configs/arms_flexmerge.json. In every FlexMerge arm all keys are listed in
per_key; singleton groups keep their own expert update and are scaled by alpha like every other group."""
import argparse
import heapq
import json
import math

from brr.common import BASE, TASKS, expert_file
from brr.groupings import make_arms


def block_for(key):
    key = key[len('vision_model.'):]
    if key.startswith('encoder.layers.'):
        return '.'.join(key.split('.')[:4])
    if key.startswith('embeddings.'):
        return '.'.join(key.split('.')[:2])
    return key.split('.')[0]


def partition(similarities, block_bytes, target_bytes):
    """Greedy FlexMerge partition. similarities: one N x N cosine matrix per block; returns the groups of every block."""
    n = len(similarities[0])
    if not sum(block_bytes) <= target_bytes <= n * sum(block_bytes):
        raise ValueError('Target must lie between one and N full copies.')
    active = [{i: (i,) for i in range(n)} for _ in similarities]
    scores, heap = [], []
    for b, matrix in enumerate(similarities):
        score = {}
        for i in range(n):
            for j in range(i + 1, n):
                value = float(matrix[i][j])
                if not math.isfinite(value) or abs(value - matrix[j][i]) > 1e-7:
                    raise ValueError('Cosine matrix must be finite and symmetric.')
                score[i, j] = value
                heapq.heappush(heap, (-value, b, i, j))
        scores.append(score)
    next_ids = [n] * len(active)
    current = n * sum(block_bytes)
    while current > target_bytes:
        _, b, i, j = heapq.heappop(heap)
        groups, score = active[b], scores[b]
        if i not in groups or j not in groups:
            continue
        node = next_ids[b]
        next_ids[b] += 1
        for k in [k for k in groups if k not in (i, j)]:
            value = min(score[min(i, k), max(i, k)], score[min(j, k), max(j, k)])
            score[min(k, node), max(k, node)] = value
            heapq.heappush(heap, (-value, b, min(k, node), max(k, node)))
        groups[node] = tuple(sorted(groups.pop(i) + groups.pop(j)))
        current -= block_bytes[b]
    return {'partitions': [sorted(map(list, g.values())) for g in active], 'parameter_bytes': current}


def block_cosines(bb, N=100):
    """Cosine between the task vectors of every pair of experts, per block (float64 Gram on the GPU)."""
    import numpy as np
    import torch
    from safetensors import safe_open
    from transformers import CLIPVisionModel
    torch.backends.cuda.matmul.allow_tf32 = False
    base = {k: v.float() for k, v in CLIPVisionModel.from_pretrained(BASE[bb]).state_dict().items()}
    files = [safe_open(str(expert_file(bb, t)), 'pt') for t in TASKS[:N]]
    blocks = sorted({block_for(k) for k in base})
    G = {b: np.zeros((N, N)) for b in blocks}
    for k in sorted(base):
        X = torch.stack([(f.get_tensor(k).float() - base[k]).reshape(-1) for f in files]).cuda().double()
        G[block_for(k)] += (X @ X.T).cpu().numpy()
    cos = {b: g / np.sqrt(np.outer(np.diag(g), np.diag(g))) for b, g in G.items()}
    nbytes = {b: sum(base[k].numel() * 4 for k in base if block_for(k) == b) for b in blocks}
    return blocks, cos, nbytes, list(base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bb', required=True)
    ap.add_argument('--K', type=int, nargs='+', required=True)
    ap.add_argument('--out')
    ap.add_argument('--check')
    a = ap.parse_args()
    blocks, cos, nbytes, keys = block_cosines(a.bb)
    nb = [nbytes[b] for b in blocks]
    arms = {}
    for K in a.K:
        fm = partition([cos[b].tolist() for b in blocks], nb, K * sum(nb))
        bp = dict(zip(blocks, fm['partitions']))
        default = make_arms(a.bb, 100, K, 0, ['D1'])[f'{a.bb}_N100K{K}_D1_s0']['default']
        arms[f'{a.bb}_N100K{K}_FM_s0'] = {'bb': a.bb, 'N': 100, 'K': K, 'rule': 'FM', 'seed': 0,
                                          'per_key': {k: bp[block_for(k)] for k in keys}, 'default': default,
                                          'backbones': fm['parameter_bytes'] / sum(nb)}
        print(f'K={K}: {fm["parameter_bytes"] / sum(nb):.4f} backbones, '
              f'{sum(len(g) == 1 for p in fm["partitions"] for g in p)} singleton groups')
    if a.check:
        ref = json.load(open(a.check))
        for name, v in arms.items():
            same = name in ref and ref[name]['per_key'] == v['per_key']
            print(name, 'identical to', a.check if same else 'DIFFERENT from', a.check)
    if a.out:
        json.dump(arms, open(a.out, 'w'))


if __name__ == '__main__':
    main()
