from args import base
import argparse, os, logging, time, torch

from tasks import colmap_convert, gs_train, gs_metric


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train parameter setting')
    parser.add_argument('-s', '--scene_root', default=r"E:\3DGS\dataset\scene2", type=str, help='set scene root')
    parser.add_argument('-i', '--cuda_id', default="0", type=str, help='set cuda id.')
    parser.add_argument('-c', '--colmap_convert', action="store_true", help='execute colmap to get camera pose.')
    parser.add_argument('-g', '--gs_train', action="store_true", help='execute gs train to get gs model.')
    parser.add_argument('-m', '--gs_metric', action="store_true", help='execute gs metric')
    shell_args = parser.parse_args()
    logging.info(shell_args)

    tandt_root = r"E:\yu\dataset\tandt_db"
    db_root = r"E:\yu\dataset\tandt_db"
    m360_root = r"E:\yu\dataset\360"

    tandt = [
        "train",
        "truck",  # tank
    ]
    db = [
        "drjohnson",
        "playroom",  # db
    ]
    m360 = [
        "flowers", "treehill",  # 360v1
        "bicycle", "garden", "stump",  # # 360v2
        "room", "counter", "kitchen", "bonsai"
    ]
    all_scenes = tandt + db + m360

    tandt_paths = [os.path.join(tandt_root, t) for t in tandt]
    db_paths = [os.path.join(db_root, d) for d in db]
    m360_paths = [os.path.join(m360_root, m) for m in m360]
    scene_paras = {scene: {"scene_root": path} for scene, path in zip(all_scenes, tandt_paths+db_paths+m360_paths)}

    eval_results = {}
    for cur_scene in all_scenes:
        print("Runing: ", cur_scene)
        shell_args.scene_root = scene_paras[cur_scene]["scene_root"]

        torch.cuda.empty_cache()

        """ colmap """""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
        if shell_args.colmap_convert:
            print("Runing ")
            from args.colmap import ColmapArgs

            args = ColmapArgs(shell_args)
            args.show_args()

            colmap_convert.colmap_convert(args)


        """ gaussian splatting """""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
        if shell_args.gs_train or shell_args.gs_metric:
            from args.scene import SceneArgs
            scene_args = SceneArgs(shell_args)
            scene_args.task = ["gs", ]
            scene_args.show_args()

            from load.loadcolmap import Scene
            scene = Scene(scene_args)

            from args.gs import GSArgs

            gs_args = GSArgs(shell_args)

            from gs.metric import SSIM, PSNR, Lpips

            metrics = [Lpips(gs_args.DEVICE), SSIM, PSNR]

            """ train scene """
            if shell_args.gs_train:
                gs_args.adaptive_scene(scene)

                # tf_logs
                if gs_args.tf:
                    tf_log_dir = os.path.join(scene.output_path,
                                              time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()))
                    gs_args.tf_log_dir = tf_log_dir

                    from tensorboardX import SummaryWriter

                    tf_logger = SummaryWriter(log_dir=tf_log_dir)

                    try:
                        from tensorboard import program

                        tb = program.TensorBoard()
                        tb.configure(argv=[None, '--logdir', tf_log_dir])
                        url = tb.launch()
                    except:
                        print("Tensorboard strat faild!")
                else:
                    tf_logger = None

                # model
                from gs import training
                model = training.GSTraining(gs_args, scene)

                # viewer
                # viewer
                from utils.network_gui import RemoteViewer
                viewer = RemoteViewer()

                gs_args.show_args()
                eval_result = gs_train.train_gs(gs_args, model, scene, tf_logger, metrics, viewer)

                if gs_args.tf: tf_logger.close()

                # statistics
                eval_results[cur_scene] = eval_result

            """ eval scene """
            if shell_args.gs_metric:

                # max_iter = max(
                #     int(folder.split("_")[1]) for folder in
                #     os.listdir(os.path.join(shell_args.scene_root, "point_cloud"))
                #     if folder.startswith("iteration_"))
                # gs_args.gs_ply = os.path.join(shell_args.scene_root, "point_cloud", 'iteration_{}'.format(str(max_iter)),
                #                             "point_cloud.ply")                                            # 30000
                gs_args.gs_ply = os.path.join(shell_args.scene_root, "point_cloud", 'iteration_final{}.ply'.format(str(30000)),)
                                                                               # "point_cloud.ply")

                # model
                from gs import gausplat
                model = gausplat.GauSplat(gs_args, scene)

                results = gs_metric.gs_metric(model, scene, metrics)

    # statistics
    if shell_args.gs_train:
        SSIM, PSNR, LPIPS, N_GS, Time = [], [], [], [], []

        for scene, results in eval_results.items():
            SSIM.append(results[0])
            PSNR.append(results[1])
            LPIPS.append(results[2])
            N_GS.append(results[3])
            Time.append(results[4])

            print(
                "Scene: {}   PSNR：{: .3f}   SSIM: {:.3f}   LPIPS： {: .3f}   N_GS(K): {: .2f}   Time(min): {: .2f} ".format(
                    scene, PSNR[-1], SSIM[-1], LPIPS[-1], N_GS[-1], Time[-1]),
            )

        from statistics import mean

        print(
            "##Avg## PSNR {: .3f}   SSIM: {:.3f}   LPIPS：{: .3f}   N_GS(K): {: .2f}   Time(min): {: .2f} ".format(
                mean(PSNR), mean(SSIM), mean(LPIPS), mean(N_GS), mean(Time)),
        )