from args.base import Args


# train gs
class GSArgs(Args):
    def __init__(self, shell_args=None):
        super().__init__(shell_args)

        self.gs_ply = None # for test

        """ train """
        self.white_background = False
        self.use_filter3d = False  # Camera-dependent filtering; baked into saved PLY files.

        self.grad_threshold = 0.0002
        self.opacity_threshold = 0.005

        self.ewma_alpha = 0.3
        self.mult_max = 32
        self.r_th = 0.2


        """lr"""
        self.lr_xyz = [0.00016, 0.0000016]
        self.lr_col_dc = 0.0025
        self.lr_col_rest = self.lr_col_dc / 20.0
        self.lr_rotation = 0.001
        self.lr_scale = 0.005
        self.lr_opacity = 0.05
        self.lr_noise = 5e5

        """ loss rate """
        self.lambda_dssim = 0.2
        self.opacity_reg = 0.01
        self.scale_reg = 0.01

        #  tf, val, tqdm freq
        self.tf = True
        self.tf_freq = 50
        self.tqdm_freq = 10
        self.tf_log_dir = None
        self.val_freq = 1000

    def adaptive_scene(self, scene):

        self.iter_max = 30_000

        self.lr_xyz = [lr * scene.radius.item() for lr in self.lr_xyz]

        # gs densify
        self.densify_start = 500
        self.densify_end = 25_000
        self.densify_step = 100


if __name__ == "__main__":
    pass



