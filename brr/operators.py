"""Within-group merge operators. Each merges one weight matrix (one key) from the task vectors of that matrix's group only
(deltas = expert - base, same key, on the GPU) and returns the merged task vector; the caller applies base + alpha * merged.
  ta   : Task Arithmetic with the CLIP convention of FlexMerge, 1.5 x group mean
  tsvm : TSV-M (Gargiulo et al., CVPR 2025), FusionBench compute_and_sum_svd_mem_reduction
  iso  : Iso-CTS (Marczak et al., ICML 2025), FusionBench iso_cts with the default common_space_fraction 0.8
  ace  : ACE-Merging (Xu et al., CVPR 2026), ported line by line from the official implementation
         (MergingStrategy.ace_merging) with its documented ViT-B/32 setting eps=1e-5, k_frac=0.5, tau=0.03.
         Two details of the original are kept on purpose: C_agg is the row mean of sum(Sigmas), broadcast onto A,
         and Delta_Res uses the uncentered W_t.
Non-matrix parameters (biases, LayerNorm, embeddings) are averaged by `ace` and merged by the other operators as above."""
import torch

ACE_DEFAULT = dict(eps=1e-5, k_frac=0.5, tau=0.03)


@torch.no_grad()
def ace_merge(task_vectors, eps=1e-5, k_frac=0.5, tau=0.03):
    device = task_vectors[0].device
    if any(v.ndim != 2 for v in task_vectors):
        return torch.mean(torch.stack(task_vectors), dim=0)
    T = len(task_vectors)
    _, in_dim = task_vectors[0].shape
    traces = torch.tensor([torch.trace(W_t.T @ W_t).item() for W_t in task_vectors])
    log_traces = torch.log(traces + 1e-12)
    gamma = torch.var(log_traces) / (torch.mean(log_traces).pow(2) + 1e-12)
    flag = bool(gamma > tau)
    avg_trace = traces.mean().item()
    Sigmas = []
    WSigma_sum = torch.zeros_like(task_vectors[0], device=device)
    Sigma_sum = torch.zeros((in_dim, in_dim), device=device)
    for W_t in task_vectors:
        W_t = W_t - W_t.mean(dim=0, keepdim=True)
        Sigma_raw = W_t.T @ W_t
        tr = torch.trace(Sigma_raw) + 1e-12
        if flag:
            Sigma_t = Sigma_raw / tr
            eps_t = eps / tr
        else:
            Sigma_t = Sigma_raw
            eps_t = eps
        Sigmas.append(Sigma_t)
        Sigma_t = Sigma_t + eps_t * torch.eye(in_dim, device=device)
        WSigma_sum += W_t @ Sigma_t
        Sigma_sum += Sigma_t
    C_agg = torch.mean(sum(Sigmas), dim=0, keepdim=True)
    if flag:
        C_agg = C_agg / (avg_trace + 1e-12)
    A = Sigma_sum + C_agg
    B = WSigma_sum
    try:
        A_inv = torch.linalg.inv(A)
    except RuntimeError:
        A_inv = torch.linalg.pinv(A)
    W_0 = B @ A_inv
    merging_vector = W_0
    if flag:
        Sigma_mean = Sigma_sum / T
        Delta_Res = torch.zeros_like(task_vectors[0], device=device)
        for W_t, S_t in zip(task_vectors, Sigmas):
            Delta_Res += W_t @ (S_t - Sigma_mean)
        Delta_Fused = Delta_Res + W_0
        U, S, Vh = torch.linalg.svd(Delta_Fused, full_matrices=False)
        r = S.numel(); k = int(r * k_frac)
        sigma_iso = S[:k].mean()
        U_k = U[:, :k]; V_k = Vh[:k, :].T
        merging_vector = merging_vector + sigma_iso * (U_k @ V_k.T)
    return merging_vector


@torch.no_grad()
def merge(backend, deltas, key='w'):
    """deltas: list of tensors (one per task in the group), all on the same device."""
    if backend == 'ta':
        return 1.5 * sum(deltas) / len(deltas)
    if backend == 'tsvm':
        from fusion_bench.method.task_singular_vector.utils.TSVM_utils import compute_and_sum_svd_mem_reduction
        return compute_and_sum_svd_mem_reduction([{key: d} for d in deltas], exclude_keys=[], accelerator=str(deltas[0].device))[key]
    if backend == 'iso':
        import contextlib, io
        from fusion_bench.method.isotropic_merging.iso_utils import iso_cts
        with contextlib.redirect_stdout(io.StringIO()):
            return iso_cts([{key: d} for d in deltas], common_space_fraction=0.8, accelerator=str(deltas[0].device))[key]
    if backend == 'ace':
        return ace_merge(deltas, **ACE_DEFAULT)
    raise ValueError(backend)
