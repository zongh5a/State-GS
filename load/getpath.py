import os


def get_cameras_file_path(scene_root, filename="images", filetype=".bin"):

    cameras_file_path = os.path.join(scene_root, "sparse", "0", filename+filetype)  # "distorted",

    return cameras_file_path


def get_img_path(scene_root, img_name, ):
    img_path = os.path.join(scene_root, "images", img_name)

    if "360" in scene_root:
        scene = os.path.basename(scene_root)
        img_dir = "images_2" if scene in ["room", "counter", "kitchen", "bonsai"] else "images_4"
        img_path = os.path.join(scene_root, img_dir, img_name)

    return img_path


def get_fuse_path(scene_root, img_name, ):

    return {
        "img_path": os.path.join(scene_root, "mvs", "images", '{}.jpg'.format(img_name)),
        "cam_path": os.path.join(scene_root, "mvs", "cams", '{:0>8}_cam.txt'.format(img_name)),
        "depth_path": os.path.join(scene_root, "mvs", "depth_est", '{}.pfm'.format(img_name)),
        "conf_path": os.path.join(scene_root, "mvs", "confidence", '{}.pfm'.format(img_name)),
        # "fused_mask_path": os.path.join(scene_root, "mvs", "fusion", 'fuse_{}.png'.format(img_name)),

        "depth_path_f": os.path.join(scene_root, "mvs", "depth_est", '{}_f.pfm'.format(img_name)),
        "conf_path_f": os.path.join(scene_root, "mvs", "confidence", '{}_f.pfm'.format(img_name)),
        # "fused_mask_path_f": os.path.join(scene_root, "mvs", "fusion", 'fuse_{}_F.png'.format(img_name)),
    }





