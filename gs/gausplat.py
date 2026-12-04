import torch, os, math
import torch.nn as nn
import numpy as np
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2


from gs.unit import base, raster
from args.gs import GSArgs
from load.loadcolmap import Scene



class GauSplat(torch.nn.Module):
    def __init__(self, args: GSArgs, scene: Scene):
        super(GauSplat, self).__init__()

        self.args = args
        self.scene = scene

        # render
        self.raster = raster.Raster(white_background = self.args.white_background)

        # activate func
        self.act_scaling = torch.exp
        self.deact_scaling = torch.log
        self.act_rotation = torch.nn.functional.normalize    #!
        self.act_opacity = torch.sigmoid
        self.deact_opacity = base.inverse_sigmoid


        self.filter_3d_baked = False
        self.register_buffer('filter_3d', None, persistent=False)

        if args.gs_ply is None:
            self.load_for_init(scene)
        else:
            self.load_lastest(args.gs_ply, sh_degree=3)
        self.compute_3d_filter()


    def render(self, camera, scale=0):

        rendered_image, screenspace_point, radii, depth_image = \
            self.raster(camera, self.get_active_paras(), self.sh_degree, scale=scale)

        return rendered_image, screenspace_point, radii, depth_image

    def get_active_paras(self):
        # activate
        rotation, scaling, opacity = \
            self.act_rotation(self._rotation), self.act_scaling(self._scaling), self.act_opacity(self._opacity)

        if self.filter_3d is not None:
            scaling_sq = scaling.square()
            filtered_sq = scaling_sq + self.filter_3d.square()
            opacity = opacity * torch.sqrt(scaling_sq.prod(dim=1) / filtered_sq.prod(dim=1)).unsqueeze(-1)
            scaling = torch.sqrt(filtered_sq)
        return self._xyz, self._col_dc, self._col_rest, rotation, scaling, opacity


    @torch.no_grad()
    def compute_3d_filter(self):
        """Compute filter radii from training cameras in rendering coordinates."""
        if not self.args.use_filter3d or self.filter_3d_baked:
            self.filter_3d = None
            return
        xyz = self._xyz
        if xyz.shape[0] == 0:
            self.filter_3d = xyz.new_empty((0, 1))
            return
        distance = torch.full((xyz.shape[0],), torch.inf, device=xyz.device, dtype=xyz.dtype)
        visible = torch.zeros(xyz.shape[0], device=xyz.device, dtype=torch.bool)
        focal_length = 0.0
        for camera in self.scene.train_cameras:
            view = camera.world_view_transform.T.to(device=xyz.device, dtype=xyz.dtype)
            camera_xyz = xyz @ view[:3, :3].T + view[:3, 3]
            z = camera_xyz[:, 2]
            uv_abs = (camera_xyz[:, :2] / z.unsqueeze(-1)).abs()
            fx = camera.img_width / (2.0 * math.tan(camera.FovX * 0.5))
            fy = camera.img_height / (2.0 * math.tan(camera.FovY * 0.5))
            valid = ((z > 0.2) & (uv_abs[:, 0] <= camera.img_width / fx * 0.575)
                     & (uv_abs[:, 1] <= camera.img_height / fy * 0.575))
            distance = torch.where(valid, torch.minimum(distance, z), distance)
            visible |= valid
            focal_length = max(focal_length, fx)
        if not visible.any() or focal_length <= 0:
            raise ValueError('filter3d requires at least one Gaussian visible in a training camera')
        distance[~visible] = distance[visible].max()
        self.filter_3d = (distance / focal_length * math.sqrt(0.2)).unsqueeze(-1)

    @torch.no_grad()
    def load_for_init(self, scene):
        self.sh_degree = 0

        xyz = scene.xyzs
        dist2 = torch.clamp_min(distCUDA2(scene.xyzs), 1e-7)
        scaling = self.deact_scaling(torch.sqrt(dist2) *0.1)[..., None].repeat(1, 3).to(xyz.device)  # ori: , mcmc: *0.1

        rotation = torch.zeros((xyz.shape[0], 4)).to(xyz.device); rotation[:, 0] = 1  # ones
        col_dc = (scene.colors.unsqueeze(1) - 0.5) / 0.28209479177387814  # (n,1,3）
        col_rest = torch.zeros_like(col_dc).repeat(1, 15, 1)
        opacity = self.deact_opacity(torch.ones((xyz.shape[0], 1), dtype=torch.float) * 0.5).to(xyz.device)   # ori: 0.1, mcmc: 0.5

        self._xyz = nn.Parameter(xyz.requires_grad_(True))  # (n, 3)
        self._scaling = nn.Parameter(scaling.requires_grad_(True))  # (n, 3)
        self._rotation = nn.Parameter(rotation.requires_grad_(True))  # (n, 4)
        self._col_dc = nn.Parameter(col_dc.contiguous().requires_grad_(True))  # (n, 1, 3)
        self._col_rest = nn.Parameter(col_rest.contiguous().requires_grad_(True))  # (n, 15, 3)
        self._opacity = nn.Parameter(opacity.requires_grad_(True))  # (n, 1)



    @torch.no_grad()
    def load_lastest(self, path, sh_degree=3):
        self.sh_degree = sh_degree

        print("Loading:", path)
        plydata = PlyData.read(path)
        comments = list(plydata.comments)
        for element in plydata.elements:
            comments.extend(element.comments)
        self.filter_3d_baked = any(str(c).strip().lower() == 'filter_3d_baked=1' for c in comments)
        self.filter_3d = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names) == 3 * (sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._col_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(
                True))
        self._col_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(
                True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        print("Num_GS: {: .3f}k".format(self._xyz.shape[0] / 1000))


    @torch.no_grad()
    def save_gaussian_model(self, iteration, output_path=None, gs_datas=None):

        if output_path is None:
            if self.args.use_filter3d and not self.filter_3d_baked:
                self.compute_3d_filter()
            xyz = self._xyz.detach().cpu().numpy()
            f_dc = self._col_dc.detach().transpose(1, 2).flatten(
                start_dim=1).contiguous().cpu().numpy()  # .transpose(1, 2)
            f_rest = self._col_rest.detach().transpose(1, 2).flatten(
                start_dim=1).contiguous().cpu().numpy()  # .transpose(1, 2)
            rotation = self._rotation.detach().cpu().numpy()
            if self.filter_3d is not None:
                _, _, _, _, active_scale, active_opacity = self.get_active_paras()
                scaling = self.deact_scaling(active_scale).detach().cpu().numpy()
                eps = torch.finfo(active_opacity.dtype).eps
                opacities = self.deact_opacity(active_opacity.clamp(eps, 1 - eps)).detach().cpu().numpy()
            else:
                scaling = self.deact_scaling(self.act_scaling(self._scaling)).detach().cpu().numpy()
                opacities = self._opacity.detach().cpu().numpy()

            data = (xyz, f_dc, f_rest, rotation, scaling, opacities, iteration)
            return data + (True,) if self.filter_3d is not None or self.filter_3d_baked else data
        else:
            xyz, f_dc, f_rest, rotation, scaling, opacities, iteration = gs_datas[:7]

        path = os.path.join(output_path, "point_cloud/iteration_{}".format(str(iteration)), "point_cloud.ply")
        os.makedirs(os.path.dirname(path), exist_ok=True)

        def construct_list_of_attributes(self):
            l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
            # All channels except the 3 DC
            for i in range(self._col_dc.shape[1] * self._col_dc.shape[2]):
                l.append('f_dc_{}'.format(i))
            for i in range(self._col_rest.shape[1] * self._col_rest.shape[2]):
                l.append('f_rest_{}'.format(i))
            l.append('opacity')
            for i in range(self._scaling.shape[1]):
                l.append('scale_{}'.format(i))
            for i in range(self._rotation.shape[1]):
                l.append('rot_{}'.format(i))
            return l

        dtype_full = [(attribute, 'f4') for attribute in construct_list_of_attributes(self)]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)

        normals = np.zeros_like(xyz)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scaling, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        baked = len(gs_datas) > 7 and bool(gs_datas[7])
        PlyData([el], comments=['filter_3d_baked=1'] if baked else []).write(path)



if __name__=="__main__":
    pass

