import torch, math

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


class Raster:
    def __init__(self, white_background=False):
        self.scaling_modifier = 1.0
        self.debug = False
        # self.antialiasing = False
        self.background = [1,1,1] if white_background else [0, 0, 0]


    def __call__(self,
                 viewpoint_camera, gs_paras, sh_degree=3, scale=0):

        pts_xyz, col_dc, col_rest, rotations, scales, opacity = gs_paras

        background = torch.tensor(self.background, dtype=torch.float32, device=pts_xyz.device)

        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(pts_xyz, dtype=pts_xyz.dtype, requires_grad=True, device=pts_xyz.device) + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FovX * 0.5)
        tanfovy = math.tan(viewpoint_camera.FovY * 0.5)

        raster_settings = GaussianRasterizationSettings(
            image_height=math.ceil(viewpoint_camera.img_height/pow(2, scale)),
            image_width=math.ceil(viewpoint_camera.img_width/pow(2, scale)),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=background,
            scale_modifier=self.scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            debug=self.debug
        )

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)
        # Rasterize visible Gaussians to image, obtain their radii (on screen).

        shs = torch.cat((col_dc, col_rest), dim=1)
        rendered_image, radii, depth_image = rasterizer( # radii, depth_image    # torch.Size([675840])
            means3D=pts_xyz,
            means2D=screenspace_points,
            shs=shs,   # shs
            colors_precomp=None,  #
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None,
        )

        rendered_image = rendered_image.clamp(0, 1)

        # if True:
        #     import numpy as np
        #     import cv2, time
        #     img = np.clip(np.transpose(rendered_image.detach().cpu().numpy(), (1, 2, 0)) * 255, 0, 255).astype(np.uint8)
        #     img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        #     cv2.imwrite("./assets/render_img_{}_{}.jpg".format(str(scale), str(time.time())), img_bgr)

        #     # from PIL import Image
        #     # depth = depth_image[0].detach().cpu().numpy()
        #     # min, max = depth.min(), depth.max()
        #     # image = Image.fromarray((depth - min) / (max - min) * 255).convert("L")
        #     # image.save("./assets/depth_image_{}_{}.jpg".format(str(scale), str(time.time())))
        #
        #     exit()

        return rendered_image, screenspace_points, radii, depth_image
