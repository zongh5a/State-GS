import cv2, os, math, sys, tqdm, random, gc, torch
import numpy as np
from plyfile import PlyData
from PIL import Image

from load import getpath, cameras
from utils import cam_tools, data_io
from load.loadbase import LoadBase
from args.scene import SceneArgs

WARNED = False


class Scene(LoadBase):
    def __init__(self, args: SceneArgs):
        super().__init__()

        self.args = args
        self.scene_root = args.scene_root
        self.scene_name = os.path.basename(args.scene_root)
        self.output_path = args.output_path

        self.zfar = 100.0
        self.znear = 0.01
        self.scale = 1.0
        self.trans = torch.tensor([0.0, 0.0, 0.0])

        self._read_scene_information()

        # gs
        if "gs" in self.args.task:
            self._save_out_cfgs(args)   # save cfg_args & cameras.json # for gs
            self.index_pool = list(range(len(self.train_cameras)))

        self._preload(args.DEVICE, args.preload_img_thresh)  # preload to device


    def pick_camera(self):
        if not len(self.index_pool):
            self.index_pool = list(range(len(self.train_cameras)))
            random.shuffle(self.index_pool)

        return self.train_cameras[self.index_pool.pop()]


    def generator_camera(self):
        # mvs
        for ref_idx in range(self.__len__()):
            ref_camera = self.all_cameras[ref_idx]
            rs_views = [ref_idx] + ref_camera.src_views.tolist()[:self.args.n_views - 1]
            imgs, extrinsics, intrinsics = [], [], []
            for i, camera_id in enumerate(rs_views):
                camera = self.all_cameras[camera_id]
                imgs.append(camera.img_gt_mvs)
                intrinsics.append(camera.intrinsic)
                extrinsics.append(camera.extrinsic)

            camera_datas = {
                "imgs": torch.stack(imgs),
                "intrinsics": torch.stack(intrinsics),
                "extrinsics": torch.stack(extrinsics),
                "depth_range": ref_camera.depth_range,  # reference view
                "depth_range_f": ref_camera.depth_range_f,  # reference view
                "filename": 'mvs/{}/' + ref_camera.img_name + "{}",
            }

            yield camera_datas


    def __len__(self):
        return len(self.all_cameras)


    def _read_scene_information(self):
        # read file
        cam_intrinsics, cam_extrinsics, xyzs_id = self._read_sfm(self.scene_root, self.args.filetype)

        # get cam info
        progress_bar = tqdm.tqdm(desc="Load camera infos", total=len(cam_extrinsics), file=sys.stdout)
        all_cameras, scores = [], []
        for extr in cam_extrinsics:
            # extr = cam_extrinsics[key]
            intr = cam_intrinsics[extr.camera_id]

            img_name = extr.name.split(".")[0]
            img_path = getpath.get_img_path(self.args.scene_root, extr.name)

            R = cam_tools.qvec2rotmat(extr.qvec)    # tensor
            T = torch.from_numpy(extr.tvec) # tensor

            height, width = intr.height, intr.width
            focal_length_x = intr.params[0]
            focal_length_y, fx, fy = intr.params[1:4] if intr.model=="PINHOLE" else intr.params[0:3]
            intrinsic, extrinsic = cam_tools.creat_cam_matrix(R, T, focal_length_x, focal_length_y, fx, fy) # torch

            # depth range
            if "mvs" in self.args.task:
                point3D_ids = extr.point3D_ids[extr.point3D_ids!=-1]    # np
                view_point3Ds = np.stack([xyzs_id[str(i)] for i in point3D_ids])
                depths = np.sort(np.matmul(extrinsic, np.vstack((view_point3Ds.T, np.ones((1, len(view_point3Ds))))))[2, :])
                depth_range = torch.tensor([np.percentile(depths, .1), depths.max()], dtype=torch.float32)#  np.percentile(depths, .1) 99.9
                depth_range_f = torch.tensor([np.percentile(depths, .1), self.fb_segment(depths)], dtype=torch.float32)#
                # print(depth_range_f, depth_range)

            # img-size <1.6k for gs
            img_gt, img_gt_mvs, intrinsic_mvs = self._prepare_img(img_path, intrinsic, height, width) # all torch

            world_view_transform = cam_tools.getWorld2View2(extrinsic, self.trans, self.scale).transpose(0, 1)  # extrinsic.T
            FovX, FovY = 2 * math.atan(width / (2 * focal_length_x)), 2 * math.atan(height / (2 * focal_length_y)) # # arctan( (w/2)/fx) ) * 2
            projection_matrix = cam_tools.getProjectionMatrix(self.znear, self.zfar, FovX, FovY).transpose(0, 1)  # projection_matrix.T
            full_proj_transform = (world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
            camera_center = world_view_transform.inverse()[3, :3]

            camera = cameras.Camera(
                img_name,
                img_path,
                camera_center,

                # mvs
                point3D_ids=extr.point3D_ids[extr.point3D_ids != -1] if "mvs" in self.args.task else None,  # for select src view
                src_views=None,
                R = R,
                T = T,
                intrinsic = intrinsic_mvs,  # crop intrinsic
                extrinsic = extrinsic,
                depth_range = depth_range if "mvs" in self.args.task else None,
                depth_range_f = depth_range_f if "mvs" in self.args.task else None,
                img_gt_mvs = img_gt_mvs if "mvs" in self.args.task else None,       # crop img
                fuse_path = getpath.get_fuse_path(self.args.scene_root, img_name),

                # gs
                img_gt = img_gt if "gs" in self.args.task else None,
                img_width = img_gt.shape[2],
                img_height = img_gt.shape[1],
                width = width,
                height = height,
                focal_length_x = focal_length_x,
                focal_length_y = focal_length_y,
                FovX = FovX,
                FovY = FovY,
                world_view_transform = world_view_transform,
                full_proj_transform = full_proj_transform,
            )

            all_cameras.append(camera)

            progress_bar.set_postfix({"img_name": img_name,})
            progress_bar.update(1)

        progress_bar.close()

        self.train_cameras = self.test_cameras = all_cameras
        self.all_cameras = all_cameras

        # camera.src_views
        if "mvs" in self.args.task:
            self._select_src_views(all_cameras, xyzs_id)  #
            self.mvs_img_size = img_gt_mvs.shape[1:]

        if "gs" in self.args.task:
            # split train and test for gs
            all_cameras = sorted(all_cameras, key=lambda x: x.img_name)
            if self.args.eval:
                self.train_cameras, self.test_cameras = [], []
                for i, camera in enumerate(all_cameras):
                    self.train_cameras.append(camera) if i % 8 != 0 else self.test_cameras.append(camera)

            # scene: translate, radius, xyzs, colors
            translate, radius = cam_tools.getNerfppNorm(self.train_cameras)
            self.radius = radius
            self.center = translate
            self.total_views = len(all_cameras)

            xyzs, colors, npoints = self._load_init_ply()
            self.xyzs = xyzs
            self.colors = colors
            self.npoints = npoints

        gc.collect()


    def _prepare_img(self, img_path, intrinsic, height, width):
        img_gt = Image.open(img_path)
        orig_w, orig_h = img_gt.size

        if orig_w > 1600:
            global WARNED
            if not WARNED: print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K."); WARNED = True
            # resize
            new_W = 1600
            new_size = new_W, round(new_W * (orig_h / orig_w))
        else:
            new_size = orig_w, orig_h

        img_gt = img_gt.resize(new_size)
        img_gt = torch.from_numpy(np.array(img_gt)).permute(2, 0, 1) / 255.0

        return img_gt, None, None


    # def _prepare_img(self, img_path, intrinsic, height, width):
    #     img_gt = np.array(Image.open(img_path), dtype=np.float32) / 255.
    #     H, W = img_gt.shape[:2]
    #
    #     crop_intrinsic = intrinsic.clone()
    #     crop_intrinsic[0, :] *= W/width
    #     crop_intrinsic[1, :] *= H/height
    #
    #     if W <= 1600:   #
    #         crop_h, crop_w = H % self.args.crop_base_mvs, W % self.args.crop_base_mvs
    #         crop_img = img_gt[crop_h // 2:H - crop_h // 2, crop_w // 2:W - crop_w // 2]
    #
    #         if crop_h % 2 == 1:
    #             crop_img = crop_img[:-1]
    #         if crop_w % 2 == 1:
    #             crop_img = crop_img[:, :-1]
    #
    #         crop_intrinsic[0, 2] -= crop_w // 2
    #         crop_intrinsic[1, 2] -= crop_h // 2
    #
    #     else:
    #         global WARNED
    #         if not WARNED: print("[ INFO ] Encountered quite large input images (>1.6K pixels width), rescaling to 1.6K."); WARNED = True
    #         # resize
    #         new_W = 1600
    #         new_H = int(new_W * (H / W))
    #         img_gt = cv2.resize(img_gt, (new_W, new_H))
    #
    #         crop_intrinsic[0, :] *= new_W / W
    #         crop_intrinsic[1, :] *= new_H / H
    #
    #         # crop
    #         crop_h= new_H % self.args.crop_base_mvs
    #         crop_img = img_gt[crop_h // 2:new_H - crop_h // 2]
    #
    #         if crop_h % 2 == 1:
    #             crop_img = crop_img[:-1]
    #         intrinsic[1, 2] -= crop_h // 2
    #
    #     img_gt = torch.tensor(img_gt).permute(2, 0, 1)
    #     crop_img = torch.tensor(crop_img).permute(2, 0, 1)
    #
    #     return img_gt, crop_img, crop_intrinsic


    def _load_init_ply(self):
        ply_paths = []
        if "sfm" in self.args.use_plys:
            ply_paths.append(os.path.join(self.args.scene_root, "points3D.ply"))
        if "mvs" in self.args.use_plys:
            ply_paths.append(os.path.join(self.args.scene_root, "mvs.ply"))

        xyzs, colors, npoints = [], [], 0
        for ply_path in ply_paths:
            try:
                vertices = PlyData.read(ply_path)['vertex']
                xyz = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
                color = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
                xyzs.append(torch.from_numpy(xyz).float())
                colors.append(torch.from_numpy(color).float())
                npoints += xyz.shape[0]
                print("Init points from {}:".format(ply_path), xyz.shape[0])
            except:
                print("Unable to locate the file {}. The initial point does not include it!".format(ply_path))

        xyzs = torch.vstack(xyzs)      # (N, 3)
        colors = torch.vstack(colors)    # (N, 3)

        save_path = os.path.join(self.args.scene_root, "init.ply")
        data_io.storePly(save_path, [xyzs, colors*255, None])

        return xyzs, colors, npoints



if __name__=="__main__":
    pass
