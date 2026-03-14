import torch


class Camera:
    def __init__(self,
                 img_name=None,
                 img_path=None,
                 camera_center=None,

                 # mvs
                 point3D_ids=None,
                 src_views=None,
                 R=None,
                 T=None,
                 intrinsic=None,
                 extrinsic=None,
                 depth_range=None,
                 depth_range_f=None,
                 img_gt_mvs=None,
                 fuse_path=None,

                 # gs
                 img_gt=None,
                 img_width=None,
                 img_height=None,
                 width=None,
                 height=None,
                 focal_length_x=None,
                 focal_length_y=None,
                 FovX=None,
                 FovY=None,
                 world_view_transform=None,
                 full_proj_transform=None,
                 ):

        # public
        self.img_name = img_name
        self.img_path = img_path
        self.camera_center = camera_center

        # mvs
        self.point3D_ids = point3D_ids
        self.src_views = src_views
        self.R = R
        self.T = T
        self.intrinsic = intrinsic
        self.extrinsic = extrinsic
        self.depth_range = depth_range
        self.depth_range_f = depth_range_f
        self.fuse_path = fuse_path
        self.img_gt_mvs = img_gt_mvs

        # gs
        self.img_gt = img_gt
        self.img_width = img_width
        self.img_height = img_height
        self.width = width
        self.height = height
        self.focal_length_x = focal_length_x
        self.focal_length_y = focal_length_y
        self.FovX = FovX
        self.FovY = FovY
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform


    def to_device(self, device, img2cuda=True):
        for attr_name in dir(self):
            attr_value = getattr(self, attr_name)

            if "img_gt" in attr_name and not img2cuda: continue

            if isinstance(attr_value, torch.Tensor):
                setattr(self, attr_name, attr_value.to(device))

