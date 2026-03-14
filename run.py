from args import base
import argparse, os, logging, time

from tasks import colmap_convert, gs_train, gs_metric



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train parameter setting')
    parser.add_argument('-s', '--scene_root', default=r"", type=str, help='set scene root')
    parser.add_argument('-i', '--cuda_id', default="0", type=str, help='set cuda id.')
    parser.add_argument('-c', '--colmap_convert', action="store_true", help='execute colmap to get camera pose.')
    parser.add_argument('-g', '--gs_train', action="store_true", help='execute gs train to get gs model.')
    parser.add_argument('-m', '--gs_metric', action="store_true", help='execute gs metric')

    shell_args = parser.parse_args()
    logging.info(shell_args)


    """ colmap """""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
    if shell_args.colmap_convert:
        print("Runing ")
        from args.colmap import ColmapArgs

        colmap_args = ColmapArgs(shell_args)
        colmap_args.show_args()

        colmap_convert.colmap_convert(colmap_args)


    """ gaussian splatting """""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
    if shell_args.gs_train or shell_args.gs_metric:
        # scene
        from args.scene import SceneArgs
        scene_args = SceneArgs(shell_args)
        scene_args.task = ["gs", ]
        scene_args.show_args()

        from load.loadcolmap import Scene
        scene = Scene(scene_args)

        # gs
        from args.gs import GSArgs
        gs_args = GSArgs(shell_args)

        # metrics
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
            from utils.network_gui import RemoteViewer
            viewer = RemoteViewer()

            gs_args.show_args()
            gs_train.train_gs(gs_args, model, scene, tf_logger, metrics, viewer)

            if gs_args.tf: tf_logger.close()

        """ eval scene """
        if shell_args.gs_metric:

            max_iter = max(
                int(folder.split("_")[1]) for folder in
                os.listdir(os.path.join(shell_args.scene_root, "point_cloud"))
                if folder.startswith("iteration_"))
            gs_args.gs_ply = os.path.join(shell_args.scene_root, "point_cloud", 'iteration_{}'.format(str(max_iter)), # 30000
                                        "point_cloud.ply")
            # gs_args.gs_ply = os.path.join(shell_args.scene_root, "point_cloud", 'iteration_final{}'.format(str(28000)),
            #                             30000
                                        # "point_cloud.ply")
            # model
            from gs import gausplat
            model = gausplat.GauSplat(gs_args, scene)

            results = gs_metric.gs_metric(model, scene, metrics)

