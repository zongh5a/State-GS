import os
from args.base import Args


class SceneArgs(Args):
    def __init__(self, shell_args):
        super().__init__(shell_args)

        self.task = []  # "mvs", "gs"
        self.filetype = ".bin"
        self.scene_root = shell_args.scene_root
        self.output_path = shell_args.scene_root
        self.preload_img_thresh = 350

        # mvs
        self.crop_base_mvs = 64 # for mvs net sample img
        self.n_views = 11

        # gs
        self.eval = True    # split images to train and test for gaussian
        self.use_plys = ["sfm", ]   # "mvs"


if __name__ == "__main__":
    pass