import torch, os, tqdm, torchvision

from utils import tfblogs
from utils.data_io import save_pfm


@torch.no_grad()
def gs_metric(model, scene, metrics, iter=None, tf_logger=None):
    os.makedirs(os.path.join(scene.scene_root, "renders"), exist_ok=True)
    LPIPS, SSIM, PSNR = metrics

    model.eval()

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    progress_bar = tqdm.tqdm(desc="Eval", total=len(scene.test_cameras),)  #leave=False,  position=1,
    ssims, psnrs, lpipss, l1_loss, fps = [], [], [], [], []
    mean_radii = 0.
    for cur_camera in scene.test_cameras:
        iter_start.record()
        rendered_img, screenspace_point, radii, depth_image = model.render(cur_camera)
        iter_end.record()

        # import numpy as np
        # radii = radii[radii!=0].float().cpu().numpy()
        # radii = radii[radii<=np.percentile(radii, 95.)]
        # mean_radii += radii.mean()
        # print(radii.min(), radii.max(), radii.mean(), mean_radii/len(scene.test_cameras))

        img_gt = cur_camera.img_gt.to(rendered_img.device)
        l1_loss.append(torch.abs((rendered_img - img_gt)).mean())
        ssims.append(SSIM(rendered_img, img_gt).item())
        psnrs.append(PSNR(rendered_img, img_gt).item())
        lpipss.append(LPIPS(rendered_img, img_gt).item())
        fps.append(1000/iter_start.elapsed_time(iter_end))

        # save_pfm(os.path.join(scene.scene_root, "renders", cur_camera.img_name + ".pfm"), depth_image[0].cpu().numpy())
        # torchvision.utils.save_image(
        #     rendered_img,
        #     os.path.join(scene.scene_root, "renders", cur_camera.img_name + "SSIM{:.3f}".format(ssims[-1])+"PSNR{: .3f}M".format(psnrs[-1])+"LPIPS{: .3f}".format(lpipss[-1])+ ".jpg"))
        # print( "img_name", cur_camera.img_name,"SSIM", "{:.3f}".format(ssims[-1]),"PSNR", "{: .3f}M".format(psnrs[-1]),"LPIPS", "{: .3f}".format(lpipss[-1]),)

        progress_bar.set_postfix({
                "img_name": cur_camera.img_name,
                "SSIM": "{:.3f}".format(ssims[-1]),
                "PSNR": "{: .3f}".format(psnrs[-1]),
                "LPIPS": "{: .3f}".format(lpipss[-1]),
                "L1_loss": "{: .4f}".format(l1_loss[-1]),
                "FPS": "{: .3f}".format(fps[-1]),
                "memory": "{:.3f}GB".format(torch.cuda.max_memory_allocated() / (1024 ** 3))
            },
            refresh=False,
        )
        progress_bar.update(1)

    progress_bar.close()

    SSIM_mean, PSNR_mean, LPIPS_mean, L1_loss_mean, fps_mean = \
        torch.tensor(ssims).mean(), torch.tensor(psnrs).mean(), torch.tensor(lpipss).mean(), torch.tensor(l1_loss).mean(), sum(fps)/len(fps)

    f_score = PSNR_mean/50. + SSIM_mean + 1-LPIPS_mean

    if tf_logger is not None:
        metrics = [SSIM_mean, PSNR_mean, LPIPS_mean, L1_loss_mean, f_score]
        tfblogs.save_tfblogs_val(iter, tf_logger, metrics, scene.scene_name, task="gs val")

    torch.cuda.empty_cache()

    results =  f_score, SSIM_mean.item(), PSNR_mean.item(), LPIPS_mean.item(), fps_mean
    print_results(results)

    return results


def print_results(results):
    f_score, SSIM_mean, PSNR_mean, LPIPS_mean, fps_mean = results
    print(
        "   PSNR : {:>4.3f}".format(PSNR_mean),
        "   SSIM : {:>4.3f}".format(SSIM_mean),
        "   LPIPS: {:>4.3f}".format(LPIPS_mean),
        "   F_score: {:>4.3f}".format(f_score),
        "   FPS: {:>5.3f}".format(fps_mean),
        "   Mem.: {:.3f}GB".format(torch.cuda.max_memory_allocated() / (1024 ** 3))
    )


if __name__ == '__main__':
    pass

