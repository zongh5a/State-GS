import os, json, tqdm
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from types import SimpleNamespace

from load import getpath
from utils import data_io

WARNED = False


class LoadBase:
    def __init__(self, ):

        self.all_cameras = None


    def __len__(self):
        return len(self.all_cameras)


    def _preload(self, device, preload_img_thresh):
        for attr_name in dir(self):
            attr_value = getattr(self, attr_name)
            # print(attr_name, type(attr_value))
            if isinstance(attr_value, torch.Tensor):
                setattr(self, attr_name, attr_value.to(device))

        img2cuda = True if len(self.all_cameras) < preload_img_thresh else False
        for cam in self.all_cameras:
            cam.to_device(device, img2cuda)


    def _read_sfm(self, scene_root, filetype):
        # read file
        extrinsic_file_path = getpath.get_cameras_file_path(scene_root, "images", filetype)
        intrinsic_file_path = getpath.get_cameras_file_path(scene_root, "cameras", filetype)
        points3D_file_path = getpath.get_cameras_file_path(scene_root, "points3D", filetype)
        ply_path = os.path.join(scene_root, "points3D.ply")

        if filetype == ".bin":
            cam_extrinsics = data_io.read_extrinsics_binary(extrinsic_file_path)
            cam_intrinsics = data_io.read_intrinsics_binary(intrinsic_file_path)
            xyzs, rgbs, errors, xyzs_id = data_io.read_points3D_binary(points3D_file_path)
        elif filetype == ".txt":
            cam_extrinsics = data_io.read_extrinsics_text(extrinsic_file_path)
            cam_intrinsics = data_io.read_intrinsics_text(intrinsic_file_path)
            xyzs, rgbs, errors, xyzs_id = data_io.read_points3D_text(points3D_file_path) #   if not os.path.exists(ply_path) else None
        else:
            print("Error camera file type!")
            exit()
        data_io.storePly(ply_path, [xyzs, rgbs, errors])

        return cam_intrinsics, cam_extrinsics, xyzs_id


    def _select_src_views(self, cameras, xyzs_id, mode ="angle", theta0=5, sigma1=1, sigma2=10):

        if mode == "dist":
            #  with camera dist, fast
            camera_centers = torch.stack([cam.camera_center for cam in cameras])
            for cam in cameras:
                cam_distance = torch.norm(cam.camera_center[None]-camera_centers, dim=-1).argsort()
                cam.src_views = cam_distance[1:11] if len(cameras) > 10 else cam_distance[1:]

        elif mode == "angle":
            # with camera angle, more accuracy, but slow
            n_cams = len(cameras)
            score_matrix = torch.zeros((n_cams, n_cams), dtype=torch.float32)

            progress_bar = tqdm.tqdm(desc="Select src views", total=n_cams)
            for i in range(n_cams):
                cam_i = cameras[i]
                for j in range(i+1, n_cams):
                    cam_j = cameras[j]
                    shared_ids = np.intersect1d(cam_i.point3D_ids, cam_j.point3D_ids)
                    if len(shared_ids)>0:
                        shared_xyzs = torch.stack([torch.tensor(xyzs_id[str(id)]) for id in shared_ids])  # (n, 3)
                        thetas = torch.acos(F.cosine_similarity(cam_i.camera_center[None] - shared_xyzs, cam_j.camera_center[None] - shared_xyzs)) * (180 / torch.pi)
                        sigma = torch.ones_like(thetas)*sigma1
                        sigma[thetas > theta0] = sigma2
                        score_matrix[i, j] = (torch.exp(-(thetas - theta0) ** 2 / (2 * (sigma ** 2)))).sum()
                    score_matrix[j, i] = score_matrix[i, j]
                progress_bar.set_postfix({"img_name": cam_i.img_name, })
                progress_bar.update(1)
            progress_bar.close()

            _, sorted_indices = torch.sort(score_matrix, dim=1, descending=True)
            for i, cam in enumerate(cameras):
                cam.src_views = sorted_indices[i, :10] if len(cameras) > 10 else sorted_indices[i]
                cam.point3D_ids = None

        else:
            print("Error mode for select src views!")


    def _save_out_cfgs(self, args):
            cfg_args = {
                "data_device": 'cuda',
                "eval": args.eval,
                "images": os.path.join(args.scene_root, "images"),
                "model_path": args.scene_root,
                "resolution": -1,
                "sh_degree": 3,
                "source_path": args.scene_root,
                "white_background": False
            }
            with open(os.path.join(args.scene_root, "cfg_args"), 'w') as cfg_log_f:
                cfg_log_f.write(str(SimpleNamespace(**cfg_args)))

            # for outputs
            json_cams = []
            for idx, cam_info in enumerate(self.all_cameras):
                json_cams.append(
                    {
                        'id': idx,
                        'img_name': cam_info.img_name,
                        'width': cam_info.width,
                        'height': cam_info.height,
                        'position': cam_info.camera_center.numpy().tolist(),
                        'rotation': [x.numpy().tolist() for x in cam_info.extrinsic[:3, :3].T],  # cam_info["R"].T? reason by sibr viewer?
                        'fx': cam_info.focal_length_x,
                        'fy': cam_info.focal_length_y,
                    }
                )
            with open(os.path.join(args.scene_root, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)


    def fb_segment(self, depths):
        # 使用K-means聚类自动确定前景/背景分割点
        kmeans = KMeans(n_clusters=2, random_state=0).fit(depths.reshape(-1, 1))
        centers = kmeans.cluster_centers_.flatten()

        # 确定哪个聚类中心代表前景（较小的深度）
        foreground_label = 0 if centers[0] < centers[1] else 1

        # 找到前景和背景之间的最佳分割点
        foreground_mask = (kmeans.labels_ == foreground_label)
        max_foreground = np.max(depths[foreground_mask])

        return max_foreground


    def load_min_voxel(self, scene_root):

        # 读取JSON文件
        with open(os.path.join(scene_root, 'fuse.json'), 'r') as file:
            data = json.load(file)

        # 提取数据到变量
        min_voxel_size = data['min_voxel_size']  # 浮点数列表 [x, y, z]
        level = data['level']  # 整数

        return torch.tensor(min_voxel_size)




if __name__=="__main__":
    pass
