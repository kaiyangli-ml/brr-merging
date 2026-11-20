"""Summarise finished runs in $BRR_OUT (default outputs/).

  python scripts/summarize.py                     # one line per run, then mean +- sd over seeds per setting
  python scripts/summarize.py --csv per_task.csv  # also write per-task test accuracy at the selected alpha
  python scripts/summarize.py --ref reference/b32_N100K10_tsvm_seed0.json   # compare with our original runs

A run is <arm>__<op> with all tasks of the arm written in test/. Reported: selected alpha, mean validation accuracy at it,
mean test accuracy over tasks at the selected alpha and at alpha = 1 (%), and the stored size of the merged weights in
backbone copies (sum over parameters of the number of groups x parameter size, divided by one backbone) together with
the routing index (one byte per task for every distinct grouping)."""
import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brr import common as C  # noqa: E402
from brr.merge_eval import load_arm  # noqa: E402

NAMES = {'D1': 'shared', 'D12': 'BRR-layer', 'D72': 'BRR-matrix', 'FM': 'FlexMerge', 'CM': 'ChannelMerging'}
NUMEL = {}


def storage(spec):
    """(backbone copies, index bytes) for an operator arm, from the grouping alone."""
    from brr.groupings import grouping_of
    bb = spec['bb']
    if bb not in NUMEL:
        from transformers import CLIPVisionConfig, CLIPVisionModel
        m = CLIPVisionModel(CLIPVisionConfig.from_pretrained(C.BASE[bb]))
        NUMEL[bb] = {k: v.numel() for k, v in m.state_dict().items()}
    num = NUMEL[bb]
    copies = sum(len(grouping_of(spec, k)) * n for k, n in num.items()) / sum(num.values())
    distinct = {json.dumps(grouping_of(spec, k)) for k in num}
    return copies, len(distinct) * spec['N']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv')
    ap.add_argument('--ref')
    ap.add_argument('--no-storage', action='store_true')
    a = ap.parse_args()
    rows, per_task = [], {}
    for sel in sorted((C.OUT / 'selected').glob('*.json')):
        run = sel.stem
        arm, op = run.rsplit('__', 1)
        s = json.loads(sel.read_text())
        al = str(float(s['alpha']))
        files = sorted((C.OUT / 'test' / run).glob('*.json'))
        recs = [json.loads(f.read_text()) for f in files]
        try:
            spec = load_arm(arm) if op != 'cm' else None
        except KeyError:
            spec = None
        N = spec['N'] if spec else 100
        if len(recs) < N or not all(al in r['scores'] for r in recs):
            print(f'{run}: incomplete ({len(recs)}/{N} tasks)')
            continue
        test = 100 * st.mean(r['scores'][al]['accuracy'] for r in recs)
        a1 = 100 * st.mean(r['scores']['1.0']['accuracy'] for r in recs) if all('1.0' in r['scores'] for r in recs) else None
        per_task[run] = {r['task']: r['scores'][al]['accuracy'] for r in recs}
        parts = arm.split('_')
        rule, seed = parts[2], parts[3]
        stor = storage(spec) if (spec and not a.no_storage) else (None, None)
        rows.append(dict(run=run, bb=parts[0], NK=parts[1], rule=rule, seed=seed, op=op, alpha=s['alpha'], val=100 * s['val'],
                         test=test, test_a1=a1, copies=stor[0], index_bytes=stor[1]))
        print(f"{run:34s} alpha={s['alpha']:<4} val={100 * s['val']:.2f} test={test:.2f}"
              + (f' test@1={a1:.2f}' if a1 is not None else '')
              + (f' storage={stor[0]:.3f} backbones + {stor[1]} B index' if stor[0] else ''))
    groups = defaultdict(list)
    for r in rows:
        groups[(r['bb'], r['NK'], r['op'], r['rule'])].append(r['test'])
    if groups:
        print('\nmean +- sd over seeds (test accuracy at the selected alpha, %)')
        for (bb, nk, op, rule), v in sorted(groups.items()):
            sd = f' +- {st.stdev(v):.2f}' if len(v) > 1 else ''
            print(f'{bb} {nk} {op:5s} {NAMES.get(rule, rule):15s} {st.mean(v):.2f}{sd}  (n={len(v)})')
    if a.csv:
        tasks = C.TASKS
        with open(a.csv, 'w') as f:
            f.write('task,' + ','.join(per_task) + '\n')
            for t in tasks:
                f.write(t + ',' + ','.join(f'{per_task[r].get(t, "")}' for r in per_task) + '\n')
    if a.ref:
        ref = json.load(open(a.ref))
        print('\ncomparison with', a.ref, '(test at the reference alpha)')
        for run, r in ref.items():
            files = list((C.OUT / 'test' / run).glob('*.json'))
            if not files:
                print(run, 'not run')
                continue
            al = str(float(r['alpha']))
            mine = {json.loads(f.read_text())['task']: json.loads(f.read_text())['scores'] for f in files}
            sel = json.loads((C.OUT / 'selected' / f'{run}.json').read_text())['alpha']
            imgs, n_diff, dmac, ok = 0, 0, [], True
            for t, sc in r['test'].items():
                if t not in mine or al not in mine[t]:
                    ok = False
                    continue
                n = sc[al]['n']
                ok &= mine[t][al]['n'] == n
                d = round((mine[t][al]['accuracy'] - sc[al]['accuracy']) * n)
                imgs = max(imgs, abs(d))
                n_diff += d != 0
                dmac.append(mine[t][al]['accuracy'] - sc[al]['accuracy'])
            dm = 100 * sum(dmac) / len(r['test'])
            ref_m = 100 * st.mean(sc[al]['accuracy'] for sc in r['test'].values())
            verdict = 'MATCH' if ok and imgs <= 4 and abs(dm) <= 0.01 and float(sel) == float(r['alpha']) else 'DIFFERENT'
            print(f'{run}: alpha ours {sel} / ref {r["alpha"]}; macro ours {ref_m + dm:.4f} / ref {ref_m:.4f} (diff {dm:+.4f} pp); '
                  f'{n_diff} tasks differ, max {imgs} images -> {verdict}')


if __name__ == '__main__':
    main()
