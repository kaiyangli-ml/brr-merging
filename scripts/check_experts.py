"""Check that the data and the expert checkpoints are set up correctly: evaluate experts on their test split and compare with
the accuracy published in their result.json (identical up to a few images is expected).

  python scripts/check_experts.py --bb b32 --tasks mnist dtd"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brr import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bb', default='b32')
    ap.add_argument('--tasks', nargs='+', default=['mnist', 'dtd'])
    a = ap.parse_args()
    import torch
    from safetensors.torch import load_file
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    clip = CLIPModel.from_pretrained(C.BASE[a.bb]).cuda().eval()
    proc, tok = CLIPProcessor.from_pretrained(C.BASE[a.bb]), CLIPTokenizer.from_pretrained(C.BASE[a.bb])
    bad = 0
    for t in a.tasks:
        ex = load_file(str(C.expert_file(a.bb, t)))
        clip.vision_model.load_state_dict({k[len('vision_model.'):]: v.float().cuda() for k, v in ex.items()}, strict=True)
        ds = C.split(t, 'test', proc)
        acc = C.tc.evaluate(clip, C.head(t, clip, tok), ds, 'cuda', 8)
        pub = C.expert_result(a.bb, t)['final']['test']
        d = round((acc - pub) * len(ds))
        bad += abs(d) > 4
        print(f'{t}: test {100 * acc:.2f} (n={len(ds)}), published {100 * pub:.2f}, difference {d} images')
    print('OK' if not bad else 'MISMATCH: check the data download (datasets/code/splits_tool.py verify) and the checkpoints')


if __name__ == '__main__':
    main()
