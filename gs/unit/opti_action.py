import torch
import torch.nn as nn


def prune_optimizer(optimizer, mask):
    optimizable_tensors = {}
    for group in optimizer.param_groups:
        if len(group["params"]) == 1:   # exclude mvs paras
            stored_state = optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

    return optimizable_tensors


def cat_tensors_to_optimizer(optimizer, tensors_dict):
    optimizable_tensors = {}
    for group in optimizer.param_groups:
        # print(group["name"],)
        assert len(group["params"]) == 1
        extension_tensor = tensors_dict[group["name"]]
        stored_state = optimizer.state.get(group['params'][0], None)
        if stored_state is not None:
            # print(group["name"], stored_state["exp_avg"].shape, extension_tensor.shape)
            stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
            stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

            del optimizer.state[group['params'][0]]
            group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
            optimizer.state[group['params'][0]] = stored_state

            optimizable_tensors[group["name"]] = group["params"][0]
        else:
            group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
            optimizable_tensors[group["name"]] = group["params"][0]

    return optimizable_tensors


def replace_tensor_to_optimizer(optimizer, name, tensor):
    optimizable_tensors = {}
    for group in optimizer.param_groups:
        if group["name"] == name:
            stored_state = optimizer.state.get(group['params'][0], None)
            stored_state["exp_avg"] = torch.zeros_like(tensor)
            stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

            del optimizer.state[group['params'][0]]
            group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
            optimizer.state[group['params'][0]] = stored_state

            optimizable_tensors[group["name"]] = group["params"][0]

    return optimizable_tensors


@torch.no_grad()
def replace_tensors_to_optimizer(gaussian, optimizer, inds=None):
    tensors_dict = {
        "xyz": gaussian._xyz,
        "col_dc": gaussian._col_dc,
        "col_rest": gaussian._col_rest,
        "opacity": gaussian._opacity,
        "scaling": gaussian._scaling,
        "rotation": gaussian._rotation
    }

    optimizable_tensors = {}
    for group in optimizer.param_groups:
        assert len(group["params"]) == 1
        tensor = tensors_dict[group["name"]]
        stored_state = optimizer.state.get(group['params'][0], None)

        if inds is not None:
            stored_state["exp_avg"][inds] = 0
            stored_state["exp_avg_sq"][inds] = 0
        else:
            stored_state["exp_avg"] = torch.zeros_like(tensor)
            stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

        del optimizer.state[group['params'][0]]
        group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
        optimizer.state[group['params'][0]] = stored_state

        optimizable_tensors[group["name"]] = group["params"][0]

    gaussian._xyz = optimizable_tensors["xyz"]
    gaussian._col_dc = optimizable_tensors["col_dc"]
    gaussian._col_rest = optimizable_tensors["col_rest"]
    gaussian._opacity = optimizable_tensors["opacity"]
    gaussian._scaling = optimizable_tensors["scaling"]
    gaussian._rotation = optimizable_tensors["rotation"]

    torch.cuda.empty_cache()

    return optimizable_tensors


