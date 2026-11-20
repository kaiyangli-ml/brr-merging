"""Merge N experts into K groups per unit, select one global scale alpha on validation, evaluate on test.

For an arm (a grouping, see brr/groupings.py) and an operator (brr/operators.py):
  build  : bank[key][q] = merged task vector of group q for every parameter key          -> OUT/banks/<arm>__<op>.pt
  val    : accuracy of every task at every alpha of the grid on <= 1000 validation images (fixed sample, seed 0)
                                                                                         -> OUT/val/<arm>__<op>/<task>.json
  select : the alpha with the highest mean validation accuracy over tasks (ties: closest to 1, then smaller)
                                                                                         -> OUT/selected/<arm>__<op>.json
  test   : test accuracy at alpha = 1 and at the selected alpha (full test split)      -> OUT/test/<arm>__<op>/<task>.json
  all    : build, val, select, test in sequence on one GPU; the bank is deleted at the end unless --keep-bank
Task t at unit u is served by its group's merged model: W = base + alpha * bank[u][group of t at u]. Task identity is
known at inference (routing by task id), as in the paper. FP32 with TF32 disabled.

  python -m brr.merge_eval --arm b32_N100K10_D72_s0 --op tsvm --mode all
The arm is looked up in configs/arms_table1.json and configs/arms_flexmerge.json unless --arms is given.
--shard i --nshard n splits the tasks of val/test across processes (run select once all val shards are done)."""
import argparse
import json
import os
import time

from brr import common as C
from brr.groupings import grouping_of
from brr.operators import merge

# initial alpha grids (paper, App. "Scale selection and candidate grids"); the same grid is used for every grouping method
GRIDS = {'tsvm': [0.8, 1.0, 1.2, 1.4, 1.6, 2.0],
         'ta': [1.0, 1.4, 1.6, 2.0, 2.5, 3.0],
         'iso': [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0],
         'ace': [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0]}
EXTENSION = [3.5, 4.0, 5.0]   # added for TA / Iso-CTS when the selection reaches 3.0 (use --grid with the extended list)
DEFAULT_ARMS = ['arms_table1.json', 'arms_flexmerge.json']


def load_arm(name, arms_file=None):
    files = [arms_file] if arms_file else [C.CONFIGS / f for f in DEFAULT_ARMS]
    for f in files:
        arms = json.loads(open(f).read())
        if name in arms:
            return arms[name]
    raise KeyError(f'{name} not found in {files}')


def group_index(groups, i):
    for q, g in enumerate(groups):
        if i in g:
            return q
    raise KeyError(i)


def build(spec, op, tasks, base, bank_path):
    import torch
    from safetensors import safe_open
    if bank_path.exists():
        print('bank exists', bank_path)
        return
    files = [safe_open(str(C.expert_file(spec['bb'], t)), 'pt') for t in tasks]
    for f in files:
        assert set(f.keys()) == set(base), 'expert keys differ from the base model'
    bank, t0 = {}, time.time()
    for n, key in enumerate(base):
        deltas = [f.get_tensor(key).float() - base[key] for f in files]
        bank[key] = []
        for g in grouping_of(spec, key):
            if len(g) == 1:                    # singleton group (FlexMerge): the task keeps its own update
                bank[key].append(deltas[g[0]].clone())
                continue
            bank[key].append(merge(op, [deltas[i].cuda() for i in g], key).detach().cpu().float())
        if n % 50 == 0:
            print('key', n, 'of', len(base), round(time.time() - t0), 's', flush=True)
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = bank_path.with_suffix('.tmp')
    torch.save(bank, tmp)
    tmp.replace(bank_path)
    print('bank saved', round(time.time() - t0), 's', flush=True)


def select(arm, tasks, grid):
    recs = {t: json.loads((C.OUT / 'val' / arm / f'{t}.json').read_text()) for t in tasks}
    trials = [{'alpha': x, 'val': sum(recs[t]['scores'][str(x)]['accuracy'] for t in tasks) / len(tasks)} for x in grid]
    best = min(trials, key=lambda r: (-r['val'], abs(r['alpha'] - 1), r['alpha']))
    rec = {'arm': arm, 'alpha': best['alpha'], 'val': best['val'], 'trials': trials,
           'at_grid_edge': best['alpha'] in (grid[0], grid[-1])}
    C.write_json(C.OUT / 'selected' / f'{arm}.json', rec)
    print('selected', rec['alpha'], 'val', round(100 * rec['val'], 2), '(at grid edge)' if rec['at_grid_edge'] else '')


def evaluate(spec, arm, tasks, base, bank_path, mode, alphas, shard, nshard):
    import torch
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
    bb = spec['bb']
    bank = torch.load(bank_path, map_location='cpu')
    clip = CLIPModel.from_pretrained(C.BASE[bb]).cuda().eval()
    proc, tok = CLIPProcessor.from_pretrained(C.BASE[bb]), CLIPTokenizer.from_pretrained(C.BASE[bb])
    torch.set_num_threads(4)
    workers = int(os.environ.get('BRR_WORKERS', '8'))
    for i, task in enumerate(tasks):
        if i % nshard != shard:
            continue
        out = C.OUT / mode / arm / f'{task}.json'
        prev = json.loads(out.read_text())['scores'] if out.exists() else {}
        todo = [x for x in alphas if str(x) not in prev]
        if not todo:
            continue
        t0 = time.time()
        head = C.head(task, clip, tok)
        ds = C.split(task, 'val', proc, max_items=1000, seed=0) if mode == 'val' else C.split(task, 'test', proc)
        delta = {k: bank[k][group_index(grouping_of(spec, k), i)] for k in base}
        scores = dict(prev)
        for alpha in todo:
            clip.vision_model.load_state_dict({k[len('vision_model.'):]: base[k] + alpha * delta[k] for k in base}, strict=True)
            acc = C.tc.evaluate(clip, head, ds, 'cuda', workers)
            clip.eval()
            scores[str(alpha)] = {'n': len(ds), 'accuracy': acc}
        C.write_json(out, {'task': task, 'arm': arm, 'mode': mode, 'scores': scores, 'seconds': time.time() - t0})
        print(mode, task, {a: round(100 * scores[str(a)]['accuracy'], 2) for a in todo}, round(time.time() - t0), 's', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--op', required=True, choices=list(GRIDS))
    ap.add_argument('--mode', required=True, choices=['build', 'val', 'select', 'test', 'all'])
    ap.add_argument('--arms', help='arms JSON (default: configs/arms_table1.json, configs/arms_flexmerge.json)')
    ap.add_argument('--grid', help='comma-separated alpha grid replacing the default of the operator')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--keep-bank', action='store_true')
    a = ap.parse_args()
    spec = load_arm(a.arm, a.arms)
    arm = f'{a.arm}__{a.op}'
    tasks = C.TASKS[:spec['N']]
    grid = [float(x) for x in a.grid.split(',')] if a.grid else GRIDS[a.op]
    if a.mode == 'select':
        return select(arm, tasks, grid)
    import torch
    from transformers import CLIPVisionModel
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = {k: v.detach().cpu().clone().float() for k, v in CLIPVisionModel.from_pretrained(C.BASE[spec['bb']]).state_dict().items()}
    bank_path = C.OUT / 'banks' / f'{arm}.pt'
    if a.mode in ('build', 'all'):
        build(spec, a.op, tasks, base, bank_path)
    if a.mode in ('val', 'all'):
        evaluate(spec, arm, tasks, base, bank_path, 'val', grid, a.shard, a.nshard)
    if a.mode == 'all':
        select(arm, tasks, grid)
    if a.mode in ('test', 'all'):
        sel = json.loads((C.OUT / 'selected' / f'{arm}.json').read_text())['alpha']
        evaluate(spec, arm, tasks, base, bank_path, 'test', sorted({1.0, float(sel)}), a.shard, a.nshard)
    if a.mode == 'all' and not a.keep_bank:
        bank_path.unlink()


if __name__ == '__main__':
    main()
