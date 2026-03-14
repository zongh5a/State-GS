import torch, tqdm, math

from utils import tfblogs
from tasks.gs_metric import gs_metric
from gs.training import GSTraining
from load.loadcolmap import Scene
from args.gs import GSArgs


def train_gs(args: GSArgs, model: GSTraining, scene: Scene, tf_logger=None, metrics=None, viewer=None):
    # optimizer
    lrs = [
        {'params': [model._xyz], 'lr': args.lr_xyz[0], "name": "xyz"},
        {'params': [model._col_dc], 'lr': args.lr_col_dc, "name": "col_dc"},
        {'params': [model._col_rest], 'lr': args.lr_col_rest, "name": "col_rest"},
        {'params': [model._scaling], 'lr': args.lr_scale, "name": "scaling"},
        {'params': [model._rotation], 'lr': args.lr_rotation, "name": "rotation"},
        {'params': [model._opacity], 'lr': args.lr_opacity, "name": "opacity"},
    ]
    optimizer = torch.optim.Adam(lrs, lr=0.0, eps=1e-15)

    # load to device
    model.to(args.DEVICE)

    """ train """
    iter_best, f_best =0,  0.0
    progress_bar = tqdm.tqdm(desc="Training", total=args.iter_max, position=0,)

    for iter in range(1, args.iter_max+1):
        """ viewer """
        if viewer is not None:
            viewer(model, scene, iter, args.iter_max)

        """ training """
        optimizer.param_groups[0]["lr"] = math.exp(math.log(args.lr_xyz[0]) * (1 - iter / args.iter_max) +
                                                   math.log(args.lr_xyz[1]) * iter / args.iter_max)
        """ forward & backward """
        camera = scene.pick_camera()
        rendered_image, screenspace_point, radii, _ = model.render(camera)
        total_loss, l1_loss, ssim_loss = \
            model.loss_func_mcmc(rendered_image, camera.img_gt.to(args.DEVICE))  # loss_func_mcmc
        total_loss.backward()

        with torch.no_grad():
            """ update progress_bar & tf log """
            model.show_process(progress_bar, iter, optimizer, total_loss)

            if args.tf and iter % args.tf_freq == 0:
                losses = [l.item() for l in [total_loss, l1_loss, ssim_loss]]
                tfblogs.save_tfblogs_train(iter, tf_logger, model, losses, scene.scene_name, task="gs train")

            """ eval test set """
            if metrics is not None and iter % args.val_freq == 0:
                f_score, SSIM, PSNR, LPIPS, fps = gs_metric(model, scene, metrics, iter, tf_logger)

                if f_score > f_best:
                    iter_best, f_best, eval_results = iter, f_score, [SSIM, PSNR, LPIPS]
                    gs_datas = model.save_gaussian_model(iter)
                    print("Model update! iter_best:{} metric_best:{}".format(iter_best, f_best.item()))


            """ Densification after calc grad """
            model.update_state(args, iter, optimizer, screenspace_point, radii)

            """ Optimizer step """
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            """ add noise """
            model.add_xyz_noise(optimizer.param_groups[0]["lr"])
        
        # if model._xyz.shape[0] > 7e6: break  # 1e7
        # if iter > 3000: break

    progress_bar.close()

    model.save_gaussian_model(None, scene.output_path, gs_datas)
    print("Training completed! model save in:", scene.output_path)

    eval_results.append(model._xyz.shape[0]/1000)
    eval_results.append(progress_bar.format_dict['elapsed']/60)

    return eval_results



if __name__ == "__main__":
    pass

