import torch, traceback, socket, json

from load import cameras
from gs.unit import raster



class MiniCam:
    def __init__(self, width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]



class RemoteViewer():
    _2listen = True

    def __init__(self, host = "127.0.0.1", port = 6009):
        self.conn = None
        self.raster = raster.Raster()

        if RemoteViewer._2listen:
            self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.listener.bind((host, port))
            self.listener.listen()
            self.listener.settimeout(0)
            RemoteViewer._2listen = False


    def __call__(self, gaussians, scene, iter, max_iter):
        if self.conn is None:
            try:
                conn, addr = self.listener.accept()
                print(f"\nConnected by {addr}")
                self.conn = conn
                self.conn.settimeout(None)
            except Exception as inst:
                pass

        while self.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, keep_alive, scaling_modifier = self.receive()
                if custom_cam != None:
                    self.raster.scaling_modifier = scaling_modifier
                    net_image, _, _, _ = \
                        self.raster(custom_cam, gaussians.get_active_paras(), gaussians.sh_degree)  # screenspace_point, radii, depth_image
                    net_image_bytes = memoryview(
                        (torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())

                if net_image_bytes != None:
                    self.conn.sendall(net_image_bytes)
                self.conn.sendall(len(scene.scene_root).to_bytes(4, 'little'))
                self.conn.sendall(bytes(scene.scene_root, 'ascii'))

                if do_training and ((iter < int(max_iter)) or not keep_alive):
                    break
            except Exception as e:
                self.conn = None


    def receive(self,):
        messageLength = self.conn.recv(4)
        messageLength = int.from_bytes(messageLength, 'little')
        message = self.conn.recv(messageLength)
        message = json.loads(message.decode("utf-8"))

        width = message["resolution_x"]
        height = message["resolution_y"]

        if width != 0 and height != 0:
            try:
                do_training = bool(message["train"])
                fovy = message["fov_y"]
                fovx = message["fov_x"]
                znear = message["z_near"]
                zfar = message["z_far"]
                do_shs_python = bool(message["shs_python"])
                do_rot_scale_python = bool(message["rot_scale_python"])
                keep_alive = bool(message["keep_alive"])
                scaling_modifier = message["scaling_modifier"]
                world_view_transform = torch.reshape(torch.tensor(message["view_matrix"]), (4, 4)).cuda()
                world_view_transform[:, 1] = -world_view_transform[:, 1]
                world_view_transform[:, 2] = -world_view_transform[:, 2]
                full_proj_transform = torch.reshape(torch.tensor(message["view_projection_matrix"]), (4, 4)).cuda()
                full_proj_transform[:, 1] = -full_proj_transform[:, 1]

                custom_cam = cameras.Camera(
                    img_width=width,
                    img_height=height,
                    FovX=fovx,
                    FovY=fovy,
                    world_view_transform=world_view_transform,
                    full_proj_transform=full_proj_transform,
                    camera_center= torch.inverse(world_view_transform)[3][:3]
                )
                # custom_cam = MiniCam(width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform)
            except Exception as e:
                print("")
                traceback.print_exc()
                raise e
            return custom_cam, do_training, keep_alive, scaling_modifier
        else:
            return None, None, None, None


