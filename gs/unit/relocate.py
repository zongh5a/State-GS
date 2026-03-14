import torch, math
from diff_gaussian_rasterization import compute_relocation

from gs.unit import base, opti_action

N_max = 51
binoms = torch.zeros((N_max, N_max)).float().cuda()
for n in range(N_max):
    for k in range(n+1):
        binoms[n, k] = math.comb(n, k)

def compute_relocation_cuda(opacity_old, scale_old, N):
    N.clamp_(min=1, max=N_max-1)
    return compute_relocation(opacity_old, scale_old, N, binoms, N_max)

@torch.no_grad()
def update_params(gaussian, idxs, ratio):

    opacity, scaling = gaussian.act_opacity(gaussian._opacity), gaussian.act_scaling(gaussian._scaling)
    new_opacity, new_scaling = compute_relocation_cuda(
        opacity_old=opacity[idxs, 0],
        scale_old=scaling[idxs],
        N=ratio[idxs, 0] + 1
    )
    new_opacity = torch.clamp(new_opacity.unsqueeze(-1), max=1.0 - torch.finfo(torch.float32).eps, min=0.005)
    new_opacity = gaussian.deact_opacity(new_opacity)
    new_scaling = gaussian.deact_scaling(new_scaling.reshape(-1, 3))

    return gaussian._xyz[idxs], gaussian._col_dc[idxs], gaussian._col_rest[idxs], new_opacity, new_scaling, \
    gaussian._rotation[idxs]


@torch.no_grad()
def sample_alives(opacity, alive_mask, num):

    probs = opacity[alive_mask]
    probs = probs / (probs.sum() + torch.finfo(torch.float32).eps)
    sampled_idxs = torch.multinomial(probs, num, replacement=True)
    alive_indices = alive_mask.nonzero(as_tuple=True)[0]
    sampled_idxs = alive_indices[sampled_idxs]
    ratio = torch.bincount(sampled_idxs).unsqueeze(-1)

    return sampled_idxs, ratio