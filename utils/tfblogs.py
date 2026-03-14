import torch


@ torch.no_grad()
def save_tfblogs_train(iteration, tf_logger, model, losses, scene="", task="gs train"):
    total_loss, l1_loss, ssim_value = losses

    tf_logger.add_scalars(
        '{}/{}/meta'.format(task, scene),
        {
            "total_loss": total_loss,
            "l1_loss": l1_loss,
            "ssim_loss": ssim_value,
            "absorb_rate": model.gs_state.r_absorb_rate,
        },
        iteration,
    )
    tf_logger.add_scalars(
        '{}/{}/points'.format(task, scene),
        {
            "num_GS": model._opacity.shape[0],
            "n_mature": model.gs_state.n_mature,
            "n_optimizer": model.gs_state.n_optimizer,
            "n_explorer": model.gs_state.n_explorer,
            "n_redundant": model.gs_state.n_redundant,
        },
        iteration,
    )


@ torch.no_grad()
def save_tfblogs_val(iteration, tf_logger, metrics, scene="", task="gs val"):

    ssim, psnr, lpips, l1_loss, f_overall = metrics

    tf_logger.add_scalars(
        '{}/{}'.format(task, scene),
        {
            "f_overall": f_overall,
            "l1_loss": l1_loss,
        },
        iteration,
    )
    tf_logger.add_scalar('{}/{}/psnr'.format(task, scene), psnr, iteration)
    tf_logger.add_scalar('{}/{}/ssim'.format(task, scene), ssim, iteration)
    tf_logger.add_scalar('{}/{}/lpips'.format(task, scene), lpips, iteration)

    # tf_logger.add_image('{}/rendered_image'.format(mode), outputs["rendered_image"].detach().cpu().numpy(), iteration)  # .copy()
    # tf_logger.add_image('{}/gt_image'.format(mode), cur_camera["img"].detach().cpu().numpy(), iteration)


