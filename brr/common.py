"""Paths, task list, expert checkpoints, zero-shot heads and data splits.

Environment variables (all optional):
  BRR_EXPERTS  directory holding the two expert repositories downloaded from Hugging Face
               (default: <repo>/experts), i.e. <BRR_EXPERTS>/clip-vit-b32-100tasks/<task>/vision_model/model.safetensors
  BRR_OUT      output directory for merged banks and accuracies (default: <repo>/outputs)
Images are read from <repo>/datasets/data/<task>/ (written by datasets/code/run_prep.sh; a symlink to a large disk is fine)
with the shipped split indices in <repo>/datasets/splits/<task>/.
Heads, image preprocessing and the evaluation loop are those used to train the experts (datasets/code/train_clip.py):
the 20 FusionBench tasks use datasets/classes_fb/<task>.json, the other 80 datasets/classes/<task>.json; a class
embedding is the renormalised mean of the L2-normalised template embeddings."""
import importlib.util
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / 'datasets'
EXPERTS = Path(os.environ.get('BRR_EXPERTS', REPO / 'experts'))
OUT = Path(os.environ.get('BRR_OUT', REPO / 'outputs'))
CONFIGS = REPO / 'configs'

BACKBONES = {   # short name -> (Hugging Face base model, expert repository folder, number of transformer layers)
    'b32': ('openai/clip-vit-base-patch32', 'clip-vit-b32-100tasks', 12),
    'l14': ('openai/clip-vit-large-patch14', 'clip-vit-l14-100tasks', 24),
}
BASE = {k: v[0] for k, v in BACKBONES.items()}
LAYERS = {k: v[2] for k, v in BACKBONES.items()}
# the six grouping units of every transformer layer (the "weight matrices" of BRR-matrix)
MATS = ['self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight', 'self_attn.out_proj.weight',
        'mlp.fc1.weight', 'mlp.fc2.weight']

TASKS = (CONFIGS / 'tasks.txt').read_text().split()          # fixed task order; N < 100 uses the first N tasks
FB20 = set((DATA / 'code' / 'tasks_fb20.txt').read_text().split())
assert len(TASKS) == 100

_spec = importlib.util.spec_from_file_location('train_clip', DATA / 'code' / 'train_clip.py')
tc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tc)


def units(L):
    return [f'vision_model.encoder.layers.{b}.{m}' for b in range(L) for m in MATS]


def expert_file(bb, task):
    return EXPERTS / BACKBONES[bb][1] / task / 'vision_model' / 'model.safetensors'


def expert_result(bb, task):
    """result.json of the expert (split sizes, zero-shot and fine-tuned accuracy)."""
    return json.loads((EXPERTS / BACKBONES[bb][1] / task / 'result.json').read_text())


def head_spec(task):
    return json.loads((DATA / ('classes_fb' if task in FB20 else 'classes') / f'{task}.json').read_text())


def split(task, name, processor, max_items=None, seed=0):
    """The strict split `name` (train/val/test) of `task`; validation is subsampled to max_items images (seed 0)."""
    spec = head_spec(task)
    lm = {v: i for i, v in enumerate(spec['label_values'])} if 'label_values' in spec else None
    ds = tc.Split(task, [name], processor, lm)
    if max_items and len(ds) > max_items:
        import numpy as np
        keep = sorted(np.random.default_rng(seed).choice(len(ds), max_items, replace=False).tolist())
        ds.items = [ds.items[i] for i in keep]
    return ds


def head(task, clip, tok, device='cuda'):
    s = head_spec(task)
    return tc.zero_shot_head(clip, tok, s['classnames'], s['templates'], device)


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)
