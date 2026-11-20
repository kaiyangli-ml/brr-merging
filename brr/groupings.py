"""Balanced random groupings (shared grouping, BRR-layer, BRR-matrix).

Grouping units are the six weight matrices of every transformer layer (q, k, v, out, fc1, fc2). For N tasks and budget K,
a balanced grouping splits the N experts into K groups of N/K. With rng = numpy default_rng(seed_of(bb, N, K, s)) the draws
are, in this order: one grouping `base`, one grouping per layer, one grouping per weight matrix. Then
  D1  (shared grouping): every parameter uses `base`
  D12 (BRR-layer)      : the six matrices of layer b use the grouping of layer b
  D72 (BRR-matrix)     : every weight matrix uses its own grouping
Parameters outside the units (biases, LayerNorms, embeddings, patch convolution) use `base` in every rule.
An arm is {'bb', 'N', 'K', 'rule', 'seed', 'per_key': {key: grouping}, 'default': grouping}; a grouping is a sorted list of
K sorted lists of task indices into the first N tasks of configs/tasks.txt. The rule names D1/D12/D72 are kept from our
experiment logs so that arm names match configs/arms_table1.json.

  python -m brr.groupings --bb b32 --N 100 --K 10 --seeds 0-4 --out configs/my_arms.json
  python -m brr.groupings --check configs/arms_table1.json      # regenerates every arm of a file and compares"""
import argparse
import json

import numpy as np

from brr.common import LAYERS, units

RULES = {'D1': 'shared', 'D12': 'BRR-layer', 'D72': 'BRR-matrix'}


def seed_of(bb, N, K, s):
    return 250000 + 1000 * N + 10 * K + s + (7 if bb == 'l14' else 0)


def balanced(rng, N, K):
    assert N % K == 0, 'balanced groups need K | N'
    perm = rng.permutation(N)
    return sorted(sorted(int(x) for x in perm[k::K]) for k in range(K))


def make_arms(bb, N, K, s, rules=('D1', 'D12', 'D72')):
    L = LAYERS[bb]
    us = units(L)
    rng = np.random.default_rng(seed_of(bb, N, K, s))
    base = balanced(rng, N, K)
    blocks = {b: balanced(rng, N, K) for b in range(L)}
    mats = {u: balanced(rng, N, K) for u in us}
    per_key = {'D1': {}, 'D12': {u: blocks[int(u.split('layers.')[1].split('.')[0])] for u in us}, 'D72': mats}
    return {f'{bb}_N{N}K{K}_{r}_s{s}': {'bb': bb, 'N': N, 'K': K, 'rule': r, 'seed': s, 'per_key': per_key[r], 'default': base}
            for r in rules}


def grouping_of(spec, key):
    return spec['per_key'].get(key, spec['default'])


def parse_seeds(x):
    a, _, b = x.partition('-')
    return list(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bb', choices=list(LAYERS))
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--K', type=int, nargs='+')
    ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--rules', nargs='+', default=['D1', 'D12', 'D72'])
    ap.add_argument('--out')
    ap.add_argument('--check', help='arms JSON to regenerate and compare (D1/D12/D72 arms only)')
    a = ap.parse_args()
    if a.check:
        ref = json.load(open(a.check))
        n = bad = 0
        for name, v in ref.items():
            if v['rule'] not in RULES:
                continue
            new = make_arms(v['bb'], v['N'], v['K'], v['seed'], [v['rule']])[name]
            n += 1
            bad += any(new[x] != v[x] for x in ('per_key', 'default'))
        print(f'{a.check}: {n} arms regenerated, {bad} differ')
        raise SystemExit(1 if bad else 0)
    arms = {}
    for K in a.K:
        for s in parse_seeds(a.seeds):
            arms.update(make_arms(a.bb, a.N, K, s, a.rules))
    json.dump(arms, open(a.out, 'w'))
    print(len(arms), 'arms ->', a.out)


if __name__ == '__main__':
    main()
