import torch

from args.gs import GSArgs
from load.loadcolmap import Scene
from gs import gausplat, state
from gs.unit import base, densify


try:
    from fused_ssim import fused_ssim
    ssim_val = fused_ssim
except:
    from gs.metric import SSIM
    ssim_val = SSIM



class GSTraining(gausplat.GauSplat):
    def __init__(self, args: GSArgs, scene: Scene) -> None:
        super(GSTraining, self).__init__(args, scene)

        self.gs_state = state.GaussianState(args)

        self.denom = torch.zeros(self._xyz.shape[0]).to(args.DEVICE)
        self.xy_gradient_accum = torch.zeros(self._xyz.shape[0]).to(args.DEVICE)


    """"""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
    @torch.no_grad()
    def update_state(self, args, iter, optimizer, screenspace_point, radii):

        do_active_sh_degree = iter % 1000 == 0 and self.sh_degree < 3
        do_accum_grad = iter<=self.args.densify_end

        if do_active_sh_degree: self.sh_degree += 1

        if do_accum_grad:
            vis_radii = radii > 0
            self.denom[vis_radii] += 1
            self.xy_gradient_accum[vis_radii] += torch.norm(screenspace_point.grad[vis_radii, :2], dim=-1).squeeze() # (n)

        if iter % self.args.densify_step == 0:
            need_convert = self.args.densify_start < iter < self.args.densify_end
            self.gs_state.update(self, optimizer, need_convert)

            # reset grad
            self.denom = torch.zeros(self._xyz.shape[0]).to(self._xyz.device)
            self.xy_gradient_accum = torch.zeros(self._xyz.shape[0]).to(self._xyz.device)
            self.compute_3d_filter()


    @torch.no_grad()
    def add_xyz_noise(self, xyz_lr):

        scaling, rotation = self.act_scaling(self._scaling), self.act_rotation(self._rotation)
        L = base.build_scaling_rotation(scaling, rotation)
        actual_covariance = L @ L.transpose(1, 2)

        def op_sigmoid(x, k=100, x0=0.995):
            return 1 / (1 + torch.exp(-k * (x - x0)))

        opacity = self.act_opacity(self._opacity)
        noise = torch.randn_like(self._xyz) * (op_sigmoid(1 - opacity)) * self.args.lr_noise * xyz_lr
        noise = torch.bmm(actual_covariance, noise.unsqueeze(-1)).squeeze(-1)

        self._xyz.add_(noise)


    # ==============================================================================================
    def loss_func(self, rendered_img, img_gt):

        ssim_loss = 1.0 - ssim_val(rendered_img[None], img_gt[None])
        l1_loss = torch.abs(rendered_img - img_gt).mean() #+ \
                 # ((rendered_img - img_gt) ** 2).mean()
        total_loss = (1.0 - self.args.lambda_dssim) * l1_loss +  self.args.lambda_dssim * ssim_loss

        return total_loss, l1_loss, ssim_loss


    def loss_func_mcmc(self, rendered_img, img_gt):
        total_loss, l1_loss, ssim_loss = self.loss_func(rendered_img, img_gt)
        total_loss += self.args.opacity_reg * torch.abs(self.act_opacity(self._opacity)).mean()
        total_loss += self.args.scale_reg * torch.abs(self.act_scaling(self._scaling)).mean()

        return total_loss, l1_loss, ssim_loss


    def show_process(self, progress_bar, iter, optimizer, total_loss, neg=False):
        if iter % self.args.tqdm_freq == 0:
            progress_bar.set_postfix({
                "xyz_lr": "{:.6f}".format(optimizer.param_groups[0]['lr']),
                "num_GS": "{: .3f}k".format(self._opacity.shape[0] / 1000),
                "total_loss": "{: .3f}".format(total_loss.item()),
                "memory": "{:.3f}GB".format(torch.cuda.max_memory_allocated() / (1024 ** 3)),
            })

            if neg:
                progress_bar.update(-self.args.densify_step)
            else:
                progress_bar.update(self.args.tqdm_freq)
