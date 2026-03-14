from args.base import Args


# train gs
class ColmapArgs(Args):
    def __init__(self, shell_args):
        super().__init__(shell_args)

        self.no_gpu = False
        self.skip_matching = False
        self.camera = "OPENCV"
        self.colmap_executable = ""
        self.resize = False
        self.magick_executable = ""
        self.scene_root = shell_args.scene_root
