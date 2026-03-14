import torch, math
import numpy as np


def getNerfppNorm(cam_info):
    def get_center_and_diag(cam_centers):
        cam_centers = torch.hstack(cam_centers)
        avg_cam_center = torch.mean(cam_centers, axis=1, keepdims=True)
        center = avg_cam_center
        dist = torch.linalg.norm(cam_centers - center, axis=0, keepdims=True)
        diagonal = torch.max(dist)
        return center.flatten(), diagonal

    cam_centers = []

    for cam in cam_info:
        W2C = getWorld2View2(cam.extrinsic)
        C2W = torch.linalg.inv(W2C)
        cam_centers.append(C2W[:3, 3:4])

    center, diagonal = get_center_and_diag(cam_centers)
    radius = diagonal * 1.1

    translate = -center

    return translate, radius

def getWorld2View2(extrinsic, translate=np.array([.0, .0, .0]), scale=1.0):

    C2W = torch.linalg.inv(extrinsic)
    # print(extrinsic.shape, C2W.shape)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center

    return torch.linalg.inv(C2W)


def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovX = math.tan((fovX / 2))
    tanHalfFovY = math.tan((fovY / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)   #0
    P[1, 2] = (top + bottom) / (top - bottom)   #0
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def qvec2rotmat(qvec):
    return torch.tensor([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]], dtype=torch.float32)

def rotmat2qvec(R):
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = np.array([
        [Rxx - Ryy - Rzz, 0, 0, 0],
        [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
        [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
        [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def fov2focal(fov, pixels):
    return pixels / (2 * math.tan(fov / 2))

def focal2fov(focal, pixels):
    return 2*math.atan(pixels/(2*focal))

def creat_cam_matrix(R, T, focal_length_x, focal_length_y, fx, fy):
    extrinsic = torch.zeros((4, 4), dtype=torch.float32)
    extrinsic[:3, :3] = R  #.transpose()
    extrinsic[:3, 3] = T
    extrinsic[3, 3] = 1.0

    intrinsic = torch.zeros((3, 3), dtype=torch.float32)
    intrinsic[0, 0] = focal_length_x
    intrinsic[0, -1] = fx
    intrinsic[1, 1] = focal_length_y
    intrinsic[1, -1] = fy
    intrinsic[2, 2] = 1.0

    return intrinsic, extrinsic


def sort_cameras(camera_centers):
    """
        sort cameras, Make the nearest camera continuous
        camera_centers = torch.stack([cam_info["camera_center"] for cam_info in all_cameras])
        sorted_indices = cam_tools.sort_cameras(camera_centers)
        all_cameras = [cam_infos[i] for i in sorted_indices]
    @param camera_centers:
    @return:
    """
    sorted_indices = [0]
    remaining_indices = list(range(1, len(camera_centers)))

    # Greedy algorithm:  gradually select the camera closest to the current camera
    while remaining_indices:
        last_index = sorted_indices[-1]
        last_center = camera_centers[last_index]

        remaining_distances = torch.linalg.norm(camera_centers[remaining_indices] - last_center[None], axis=1)
        next_index = remaining_indices[torch.argmin(remaining_distances)]

        sorted_indices.append(next_index)
        remaining_indices.remove(next_index)

    return sorted_indices
















