import torch

from gs.unit import opti_action


@torch.no_grad()
def densify_postfix(gaussian, optimizer, new_gs_args):
    new_xyz, new_col_dc, new_col_rest, new_opacity, new_scaling, new_rotation = new_gs_args

    optimizable_tensors = opti_action.cat_tensors_to_optimizer(
        optimizer,
        {
            "xyz": new_xyz,
            "col_dc": new_col_dc,
            "col_rest": new_col_rest,
            "opacity": new_opacity,
            "scaling": new_scaling,
            "rotation": new_rotation}
    )
    gaussian._xyz = optimizable_tensors["xyz"]
    gaussian._col_dc = optimizable_tensors["col_dc"]
    gaussian._col_rest = optimizable_tensors["col_rest"]
    gaussian._opacity = optimizable_tensors["opacity"]
    gaussian._scaling = optimizable_tensors["scaling"]
    gaussian._rotation = optimizable_tensors["rotation"]


@torch.no_grad()
def prune_postfix(gaussian, optimizer, valid_points_mask):
    optimizable_tensors = opti_action.prune_optimizer(optimizer, valid_points_mask)

    gaussian._xyz = optimizable_tensors["xyz"]
    gaussian._col_dc = optimizable_tensors["col_dc"]
    gaussian._col_rest = optimizable_tensors["col_rest"]
    gaussian._opacity = optimizable_tensors["opacity"]
    gaussian._scaling = optimizable_tensors["scaling"]
    gaussian._rotation = optimizable_tensors["rotation"]