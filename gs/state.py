import torch, math

from args.gs import GSArgs
from gs.unit import opti_action, relocate, densify


class GaussianState():
    def __init__(self, args: GSArgs):
        self.args = args
        self.n_mature, self.n_optimizer, self.n_explorer, self.n_redundant = 0, 0, 0, 0

        self.eta = 0.0
        self.E_Tput = 0
        self.E_Tput_max = 0.
        self.r_absorb_rate = 1.
        self.explorer_mult = self.args.mult_max

        self.redundant_mask_last = None
        self.optimizer_level = None
        self.add_flag = True


    def update(self, gaussian, optimizer, need_convert=True):

        self._monitor_states(gaussian)
        if need_convert:
            self._monitor_perform()
            self._convert_states(gaussian, optimizer)
            if self.add_flag:
                self._adaptive_control()
                self._inject_explorer(gaussian, optimizer)


    @torch.no_grad()
    def _monitor_states(self, gaussian):
        self.cur_opacity = gaussian.act_opacity(gaussian._opacity).squeeze()

        opacity_mask = self.cur_opacity > self.args.opacity_threshold  # =
        # grad_mask = ((gaussian.xy_gradient_accum / gaussian.denom) > self.args.grad_threshold) & (gaussian.denom > 0)
        grad_mask = gaussian.xy_gradient_accum > (self.args.grad_threshold * gaussian.denom)

        # mature, optimizer, explorer, redundant
        # self.mature_mask = opacity_mask & (~grad_mask)
        # self.optimizer_mask = opacity_mask & grad_mask
        # self.explorer_mask = (~opacity_mask) & grad_mask
        # self.redundant_mask = (~opacity_mask) & (~grad_mask)
        # bit0=opacity, bit1=grad
        state_code = (opacity_mask.int() << 1) | grad_mask.int()
        self.mature_mask = state_code == 0b10  # opacity=1, grad=0
        self.optimizer_mask = state_code == 0b11  # opacity=1, grad=1
        self.explorer_mask = state_code == 0b01  # opacity=0, grad=1
        self.redundant_mask = state_code == 0b00  # opacity=0, grad=0

        # pick explorer
        self._monitor_optimizer()  # self.explorer_mask

        self.n_mature, self.n_optimizer, self.n_explorer, self.n_redundant = \
            [mask.sum().item() for mask in
             [self.mature_mask, self.optimizer_mask, self.explorer_mask, self.redundant_mask]]

        print(" ", self.n_mature, self.n_optimizer, self.n_explorer, self.n_redundant)


    def _monitor_optimizer(self, ):
        # new explorer
        if self.optimizer_level is None:
            self.optimizer_level = torch.ones_like(self.optimizer_mask).int()*-1
        else:
            if self.optimizer_level.shape[0] != self.optimizer_mask.shape[0]:
                monitor_mask = self.optimizer_level
                self.optimizer_level = torch.ones_like(self.optimizer_mask).int()* -1
                self.optimizer_level[:monitor_mask.shape[0]] = monitor_mask

            self.optimizer_level[self.optimizer_mask] += 1
            self.optimizer_level[~self.optimizer_mask] -= 1
            self.optimizer_level = torch.clamp(self.optimizer_level, min=-2, max=1)

        explorer_mask = self.optimizer_level > 0
        self.explorer_mask |= explorer_mask

        if explorer_mask.any():
            self.optimizer_mask[explorer_mask] = False

        if not self.explorer_mask.any():
            self.explorer_mask = self.optimizer_mask.clone()


    def _monitor_perform(self, ):

        # redundant : absorb_rate
        if self.redundant_mask_last is None:
            self.redundant_mask_last = self.redundant_mask
            self.n_mature_last = self.n_mature

            return

        # (n_absorb-n_reverse)/n_last
        n_gs_last = self.redundant_mask_last.shape[0]
        if self.redundant_mask_last.shape[0] != self.redundant_mask.shape[0]:
            redundant_mask_last = self.redundant_mask_last
            self.redundant_mask_last = torch.ones_like(self.redundant_mask).bool()
            self.redundant_mask_last[:n_gs_last] = redundant_mask_last

        redundant_trans = self.redundant_mask_last.int() - self.redundant_mask.int()
        n_redundant_last = self.redundant_mask_last.sum().item()
        r_absorb_rate = ((redundant_trans==1).sum()-(redundant_trans==-1).sum()).item()/(n_redundant_last+1e-6)
        # n_absorbed = (self.redundant_mask_last & ~self.redundant_mask).sum().item()
        # n_reversed = (~self.redundant_mask_last & self.redundant_mask).sum().item()
        # n_redundant_last = self.redundant_mask_last.sum().item()
        # r_absorb_rate = (n_absorbed - n_reversed) / (n_redundant_last + 1e-6)
        self.r_absorb_rate = self._ewma(r_absorb_rate, self.r_absorb_rate)

        E_Tput = (self.n_mature - self.n_mature_last) / (n_redundant_last+1e-6)
        self.E_Tput = self._ewma(E_Tput, self.E_Tput)
        self.E_Tput_max = max(self.E_Tput_max, self.E_Tput)

        self.eta = self.n_redundant / (self.n_optimizer + self.n_explorer+1e-6)

        self.redundant_mask_last = self.redundant_mask
        self.n_mature_last = self.n_mature

        print(self.E_Tput, self.E_Tput_max, self.r_absorb_rate, self.eta)

    def _adaptive_control(self):
        """ congestion control """
        r_th = self.args.r_th
        # eta_th = 1 + (self.args.mult_max - 1) * max(0., min(1., math.log(max(r_th, self.r_absorb_rate) / r_th, 1 / r_th)))
        eta_th = 1 + (self.args.mult_max - 1) * max(0., min(1., 1-math.log(max(r_th, self.r_absorb_rate), r_th)))
        if self.E_Tput == self.E_Tput_max:
            if self.explorer_mult != self.args.mult_max:
                self.args.mult_max = max(8., self.args.mult_max // 1.5)
            self.explorer_mult = self.args.mult_max
        elif self.r_absorb_rate > r_th and self.eta < eta_th:
            self.explorer_mult = max(1, min(self.args.mult_max, self.explorer_mult * 2))
        else:
            self.explorer_mult = self.explorer_mult // 2

        if self.add_flag and self.r_absorb_rate < 0.0: self.add_flag = False    # 0.1 0.0
        if not self.add_flag: self.explorer_mult = 0

        print(self.explorer_mult, self.args.mult_max, eta_th, self.add_flag)


    def _convert_states(self, gaussian, optimizer):

        if not self.redundant_mask.any(): return 0

        """ relocate """
        # sample from alive ones based on opacity
        alive_mask = self.explorer_mask if self.add_flag else ~self.redundant_mask
        reinit_idx, ratio = relocate.sample_alives(self.cur_opacity, alive_mask, num=self.n_redundant)

        (
            gaussian._xyz[self.redundant_mask],
            gaussian._col_dc[self.redundant_mask],
            gaussian._col_rest[self.redundant_mask],
            gaussian._opacity[self.redundant_mask],
            gaussian._scaling[self.redundant_mask],
            gaussian._rotation[self.redundant_mask]
        ) = relocate.update_params(gaussian, reinit_idx, ratio=ratio)

        gaussian._opacity[reinit_idx] = gaussian._opacity[self.redundant_mask]
        gaussian._scaling[reinit_idx] = gaussian._scaling[self.redundant_mask]

        opti_action.replace_tensors_to_optimizer(gaussian, optimizer, inds=reinit_idx)


    def _inject_explorer(self, gaussian, optimizer):

        """ add gaussian """
        new_gs_num =  int(self.n_explorer * self.explorer_mult)
        if new_gs_num <=0: return 0

        add_idx, ratio = relocate.sample_alives(self.cur_opacity, alive_mask=self.explorer_mask, num=new_gs_num)

        (
            new_xyz,
            new_col_dc,
            new_col_rest,
            new_opacity,
            new_scaling,
            new_rotation
        ) = relocate.update_params(gaussian, add_idx, ratio=ratio)

        gaussian._opacity[add_idx] = new_opacity
        gaussian._scaling[add_idx] = new_scaling

        new_gs_args = [new_xyz, new_col_dc, new_col_rest, new_opacity, new_scaling, new_rotation]
        densify.densify_postfix(gaussian, optimizer, new_gs_args)
        opti_action.replace_tensors_to_optimizer(gaussian, optimizer, inds=add_idx)


    def _ewma(self, x, x_last):

        return self.args.ewma_alpha * x + (1 - self.args.ewma_alpha) * x_last
