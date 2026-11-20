"""Channel Merging baseline (Zhang et al., AAAI 2025), written from the paper (no official code was available to us).

For one weight matrix: for every output channel i, the N task-vector rows delta_i^t are clustered into K clusters by spherical
K-means (rows L2-normalised, centroids renormalised), independently per channel; cluster sizes are not balanced.
Merge (Eq. 3): Theta_i^k = P_i + lam * sum_{t in C_i^k} delta_i^t; index S^t[i] = k rebuilds expert t row by row (Eq. 5),
so a uint8 index per expert and output channel is stored in addition to the K merged copies.
Choices the paper leaves open: k-means++ initialisation, one initialisation seeded by the clustering seed and the key,
at most 50 Lloyd steps, an empty cluster takes the row farthest from its centroid (all K clusters are used).
Units: the six weight matrices of every transformer layer. Other parameters use the shared grouping of the same seed.
alpha is reported on the TA scale: lam = 1.5 * alpha / (N/K).

  python -m brr.channel_merging --arm b32_N100K10_CM_s0 --mode all"""
import hashlib
import torch


def key_seed(seed, key):
    return int.from_bytes(hashlib.sha256(f'{seed}|{key}'.encode()).digest()[:7], 'big')


@torch.no_grad()
def kmeans_rows(Y, K, gen, iters=50):
    """Y [C, N, I] unit rows, one independent problem per channel c. Returns assignment [C, N] (long) and mean cosine to the centroid."""
    C, N, I = Y.shape; dev = Y.device; ar = torch.arange(C, device=dev)
    first = torch.randint(N, (C,), generator=gen, device=dev)
    cent = [Y[ar, first]]; d2 = 2 - 2 * torch.einsum('cni,ci->cn', Y, cent[0])
    for _ in range(1, K):                                     # k-means++
        p = d2.clamp_min(0) + 1e-12
        nxt = torch.multinomial(p, 1, generator=gen).squeeze(1); cent.append(Y[ar, nxt])
        d2 = torch.minimum(d2, 2 - 2 * torch.einsum('cni,ci->cn', Y, cent[-1]))
    Cn = torch.stack(cent, 1); prev = None                    # [C, K, I]
    for _ in range(iters):
        sim = torch.bmm(Y, Cn.transpose(1, 2)); A = sim.argmax(2)
        for _fix in range(K):                                 # no empty cluster
            cnt = torch.zeros(C, K, device=dev).scatter_add_(1, A, torch.ones(C, N, device=dev))
            empty = cnt == 0
            if not empty.any(): break
            own = sim.gather(2, A[..., None]).squeeze(2) + (cnt.gather(1, A) <= 1) * 10.0   # never empty another cluster
            far = own.argmin(1); rows = empty.any(1); k = empty.float().argmax(1)
            A[ar[rows], far[rows]] = k[rows]
        if prev is not None and torch.equal(A, prev): break
        prev = A.clone()
        oh = torch.nn.functional.one_hot(A, K).float()        # [C, N, K]
        Cn = torch.nn.functional.normalize(torch.bmm(oh.transpose(1, 2), Y), dim=2, eps=1e-12)
    sim = torch.bmm(Y, Cn.transpose(1, 2)); return A, sim.gather(2, A[..., None]).mean().item()


@torch.no_grad()
def channel_merge(D, K, seed, key, norm='sum', chunk=None):
    """D [N, O, I] deltas (GPU, fp32). Returns merged [K, O, I] (norm=sum: sum of the cluster, Eq. 3 without lam; norm=mean: 1.5 x cluster mean,
    the CLIP TA convention, every cluster incl. singletons), index [N, O] uint8, stats."""
    N, O, I = D.shape; dev = D.device
    gen = torch.Generator(device=dev); gen.manual_seed(key_seed(seed, key))
    chunk = chunk or max(1, int(2.5e8 // (N * I)))
    out = torch.empty(K, O, I, device=dev); idx = torch.empty(N, O, dtype=torch.uint8, device=dev); coh = []; sizes = torch.zeros(N + 1, dtype=torch.long, device=dev)
    for a in range(0, O, chunk):
        X = D[:, a:a + chunk].permute(1, 0, 2).contiguous()   # [c, N, I]
        A, c = kmeans_rows(torch.nn.functional.normalize(X, dim=2, eps=1e-12), K, gen); coh.append(c)
        oh = torch.nn.functional.one_hot(A, K).float(); cnt = oh.sum(1)    # [c, K]
        assert (cnt > 0).all() and (cnt.sum(1) == N).all()
        M = torch.bmm(oh.transpose(1, 2), X)                  # [c, K, I]
        if norm == 'mean': M = 1.5 * M / cnt[..., None]
        out[:, a:a + chunk] = M.permute(1, 0, 2); idx[:, a:a + chunk] = A.T.to(torch.uint8)
        sizes += torch.bincount(cnt.long().flatten(), minlength=N + 1)
    return out, idx, {'cos_to_centroid': sum(coh) / len(coh), 'cluster_size_hist': {int(i): int(v) for i, v in enumerate(sizes.tolist()) if v}}


def lookup(bank, idx, i):
    """Eq. 5: row r of expert i comes from group idx[i, r]."""
    return bank[idx[i].long(), torch.arange(bank.shape[1], device=bank.device)]


# ---------------------------------------------------------------------------------------------------------------------
# pipeline: build / val / select / test, same evaluation path as brr/merge_eval.py
GRID = [0.25, 0.5, 0.75, 1.0, 1.4, 1.6, 2.0, 2.5, 3.0]     # paper grid; 0.05-0.2 were added where 0.25 won (none moved)


def main():
    import argparse
    import json
    import os
    import re
    import time
    from brr import common as C
    from brr.groupings import make_arms
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, help='<bb>_N100K<K>_CM_s<seed>, e.g. b32_N100K10_CM_s0')
    ap.add_argument('--mode', required=True, choices=['build', 'val', 'select', 'test', 'all'])
    ap.add_argument('--grid', help='comma-separated alpha grid replacing the default')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--keep-bank', action='store_true')
    a = ap.parse_args()
    grid = [float(x) for x in a.grid.split(',')] if a.grid else GRID
    m = re.fullmatch(r'(b32|l14)_N100K(\d+)_CM_s(\d+)', a.arm)
    bb, K, seed = m[1], int(m[2]), int(m[3])
    tasks, N = C.TASKS[:100], 100
    q = N / K
    arm = f'{a.arm}__cm'
    lam_of = lambda x: x * 1.5 / q     # Eq. 3 of Channel Merging sums the cluster: lam = 1.5 alpha / q (TA-comparable alpha)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
    clip = CLIPModel.from_pretrained(C.BASE[bb])
    base = {'vision_model.' + k: v.detach().cpu().clone().float() for k, v in clip.vision_model.state_dict().items()}
    units = set(C.units(C.LAYERS[bb]))
    # parameters outside the units use the shared (D1) grouping of the same seed and K, merged by summation
    default = [sorted(x) for x in make_arms(bb, N, K, seed, ['D1'])[f'{bb}_N{N}K{K}_D1_s{seed}']['default']]
    bank_path = C.OUT / 'banks' / f'{arm}.pt'

    def do_build():
        if bank_path.exists():
            print('bank exists'); return
        from safetensors import safe_open
        files = [safe_open(str(C.expert_file(bb, t)), 'pt') for t in tasks]
        bank, idx, stats, t0, pb, ib = {}, {}, {}, time.time(), 0, 0
        for n, key in enumerate(base):
            D = torch.stack([f.get_tensor(key).float() - base[key] for f in files]).cuda()
            if key in units:
                b, ix, s = channel_merge(D, K, seed, key, 'sum')
                bank[key], idx[key], stats[key] = b.cpu(), ix.cpu(), s
                ib += ix.numel()
            else:
                bank[key] = torch.stack([D[x].sum(0) for x in default]).cpu()
                idx[key] = torch.tensor([next(k for k, x in enumerate(default) if i in x) for i in range(N)], dtype=torch.uint8)
                ib += N
            pb += bank[key].numel() * 4
            if n % 50 == 0:
                print('key', n, 'of', len(base), round(time.time() - t0), 's', flush=True)
        one = sum(v.numel() * 4 for v in base.values())
        C.write_json(C.OUT / 'stats' / f'{arm}.json', {'arm': arm, 'K': K, 'seed': seed, 'param_bytes_fp32': pb, 'backbones': pb / one,
                                                     'index_bytes_uint8': ib, 'build_seconds': time.time() - t0})
        bank_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = bank_path.with_suffix('.tmp'); torch.save({'bank': bank, 'idx': idx}, tmp); tmp.replace(bank_path)
        print('bank saved', round(time.time() - t0), 's', flush=True)

    def do_select():
        recs = {t: json.loads((C.OUT / 'val' / arm / f'{t}.json').read_text()) for t in tasks}
        trials = [{'alpha': x, 'lam': lam_of(x), 'val': sum(recs[t]['scores'][str(x)]['accuracy'] for t in tasks) / N} for x in grid]
        best = min(trials, key=lambda r: (-r['val'], abs(r['alpha'] - 1), r['alpha']))
        C.write_json(C.OUT / 'selected' / f'{arm}.json', {'arm': arm, 'alpha': best['alpha'], 'lam': best['lam'], 'val': best['val'],
                                                        'trials': trials, 'at_grid_edge': best['alpha'] in (grid[0], grid[-1])})
        print('selected', best)

    def do_eval(mode, alphas):
        P = torch.load(bank_path, map_location='cpu', mmap=True)
        bank, idx = P['bank'], P['idx']
        model = clip.cuda().eval()
        proc, tok = CLIPProcessor.from_pretrained(C.BASE[bb]), CLIPTokenizer.from_pretrained(C.BASE[bb])
        torch.set_num_threads(4)
        workers = int(os.environ.get('BRR_WORKERS', '8'))
        for i, task in enumerate(tasks):
            if i % a.nshard != a.shard:
                continue
            out = C.OUT / mode / arm / f'{task}.json'
            prev = json.loads(out.read_text())['scores'] if out.exists() else {}
            todo = [x for x in alphas if str(x) not in prev]
            if not todo:
                continue
            t0 = time.time(); head = C.head(task, model, tok)
            ds = C.split(task, 'val', proc, max_items=1000, seed=0) if mode == 'val' else C.split(task, 'test', proc)
            delta = {k: (bank[k][idx[k][i].long(), torch.arange(bank[k].shape[1])] if k in units else bank[k][int(idx[k][i])]) for k in base}
            scores = dict(prev)
            for alpha in todo:
                lam = lam_of(alpha)
                model.vision_model.load_state_dict({k[len('vision_model.'):]: base[k] + lam * delta[k] for k in base}, strict=True)
                acc = C.tc.evaluate(model, head, ds, 'cuda', workers); model.eval()
                scores[str(alpha)] = {'n': len(ds), 'accuracy': acc, 'lam': lam}
            C.write_json(out, {'task': task, 'arm': arm, 'mode': mode, 'scores': scores, 'seconds': time.time() - t0})
            print(mode, task, round(time.time() - t0), 's', flush=True)

    if a.mode in ('build', 'all'):
        do_build()
    if a.mode in ('val', 'all'):
        do_eval('val', grid)
    if a.mode in ('select', 'all'):
        do_select()
    if a.mode in ('test', 'all'):
        do_eval('test', [float(json.loads((C.OUT / 'selected' / f'{arm}.json').read_text())['alpha'])])
    if a.mode == 'all' and not a.keep_bank:
        bank_path.unlink()


if __name__ == '__main__':
    main()
