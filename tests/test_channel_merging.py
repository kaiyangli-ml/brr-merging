"""Channel Merging consistency checks on synthetic tensors: python -m tests.test_channel_merging"""
import json, torch
from brr.channel_merging import channel_merge, lookup, kmeans_rows
torch.manual_seed(0); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; R = {}
N, O, I = 12, 37, 16; D = torch.randn(N, O, I, device=dev)
b, ix, st = channel_merge(D, N, 0, 'k', 'sum'); R['K=N_lookup_recovers_every_expert'] = all(torch.equal(lookup(b, ix, t), D[t]) for t in range(N))
b, ix, st = channel_merge(D, 1, 0, 'k', 'sum'); R['K=1_equals_task_arithmetic'] = bool(torch.allclose(b[0], D.sum(0), atol=1e-4))
b, ix, st = channel_merge(torch.zeros_like(D), 3, 0, 'k', 'sum'); R['zero_update_gives_zero_delta_all_K_used'] = bool((b == 0).all() and min(len(set(ix[:, o].tolist())) for o in range(O)) == 3)
b1, i1, _ = channel_merge(D, 4, 3, 'k', 'sum'); b2, i2, _ = channel_merge(D, 4, 3, 'k', 'sum', chunk=5); b3, i3, _ = channel_merge(D, 4, 4, 'k', 'sum')
R['deterministic_given_seed'] = bool(torch.equal(i1, channel_merge(D, 4, 3, 'k', 'sum')[1])); R['other_seed_differs'] = not torch.equal(i1, i3)
ok = True                                                     # direct row-by-row reference of Eq. 3 and Eq. 5
for t in range(N):
    for o in range(O):
        ref = D[(i1[:, o] == i1[t, o]), o].sum(0); ok &= bool(torch.allclose(lookup(b1, i1, t)[o], ref, atol=1e-4))
R['lookup_equals_direct_eq3_eq5'] = ok
bm, im, _ = channel_merge(D, 4, 3, 'k', 'mean'); c = (im[:, 0:1] == im[0, 0]).sum().item()
R['mean_variant_is_1.5_cluster_mean'] = bool(torch.allclose(lookup(bm, im, 0)[0], 1.5 * D[im[:, 0] == im[0, 0], 0].mean(0), atol=1e-4)) and bool(torch.equal(im, i1))
c0 = torch.nn.functional.normalize(torch.randn(3, I, device=dev), dim=1); lab = torch.arange(30, device=dev) % 3   # planted clusters, one channel
Y = torch.nn.functional.normalize(c0[lab] + 0.02 * torch.randn(30, I, device=dev), dim=1)[None]; g = torch.Generator(device=dev); g.manual_seed(1)
A = kmeans_rows(Y, 3, g)[0][0]; R['recovers_planted_clusters'] = all(len(set(A[lab == k].tolist())) == 1 for k in range(3)) and len(set(A.tolist())) == 3
sc = 5 * D[0:1]; Dd = torch.cat([D[:6], D[:6] * 7.0]); _, ii, _ = channel_merge(Dd, 6, 0, 'k', 'sum'); R['cosine_ignores_row_scale'] = bool((ii[:6] == ii[6:]).float().mean() > 0.95)
print(json.dumps(R, indent=1)); assert all(R.values()); print('ALL_GATES_PASS')
