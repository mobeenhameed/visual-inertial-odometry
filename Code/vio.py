
from queue import Queue
from threading import Thread
import os

import numpy as np

from config import ConfigEuRoC
from image import ImageProcessor
from msckf import MSCKF



class VIO(object):
    def __init__(self, config, img_queue, imu_queue, viewer=None):
        self.config = config
        self.viewer = viewer

        self.img_queue = img_queue
        self.imu_queue = imu_queue
        self.feature_queue = Queue()

        self.image_processor = ImageProcessor(config)
        self.msckf = MSCKF(config)

        self.img_thread = Thread(target=self.process_img)
        self.imu_thread = Thread(target=self.process_imu)
        self.vio_thread = Thread(target=self.process_feature)
        self.img_thread.start()
        self.imu_thread.start()
        self.vio_thread.start()

    def process_img(self):
        while True:
            img_msg = self.img_queue.get()
            if img_msg is None:
                self.feature_queue.put(None)
                return
            # print('img_msg', img_msg.timestamp)

            if self.viewer is not None:
                self.viewer.update_image(img_msg.cam0_image)

            feature_msg = self.image_processor.stareo_callback(img_msg)

            if feature_msg is not None:
                self.feature_queue.put(feature_msg)

    def process_imu(self):
        while True:
            imu_msg = self.imu_queue.get()
            if imu_msg is None:
                return
            # print('imu_msg', imu_msg.timestamp)

            self.image_processor.imu_callback(imu_msg)
            self.msckf.imu_callback(imu_msg)

    def process_feature(self):
        while True:
            feature_msg = self.feature_queue.get()
            if feature_msg is None:
                return
            print('feature_msg', feature_msg.timestamp)
            result = self.msckf.feature_callback(feature_msg)

            if result is not None and self.viewer is not None:
                self.viewer.update_pose(result.cam0_pose, result.timestamp)
        


if __name__ == '__main__':
    import time
    import argparse

    from dataset import EuRoCDataset, DataPublisher, ground_truth_cam0_trajectory

    parser = argparse.ArgumentParser()
    parser.add_argument('--path', type=str, default='Data/MH_01_easy', 
        help='Path of EuRoC MAV dataset.')
    parser.add_argument('--plot', action='store_true',
        help='Save a trajectory plot (matplotlib).')
    parser.add_argument('--view', action='store_true',
        help='Deprecated alias for --plot.')
    parser.add_argument(
        '--video',
        action='store_true',
        help='With --plot, save Code/Output.mp4 (3D trajectory animation; needs ffmpeg).',
    )
    parser.add_argument(
        '--export-rpg',
        action='store_true',
        help='With --plot, write stamped poses + eval_cfg.yaml for rpg_trajectory_evaluation.',
    )
    args = parser.parse_args()

    if args.plot or args.view:
        try:
            from plotter import TrajectoryPlotter
            viewer = TrajectoryPlotter()
        except ModuleNotFoundError as exc:
            missing_module = getattr(exc, 'name', 'unknown module')
            raise SystemExit(
                "Plot dependencies are missing while --plot is enabled.\n"
                f"Missing module: {missing_module}\n"
                "Install plotting dependencies in this Python environment, e.g.:\n"
                "  pip install matplotlib"
            ) from exc
    else:
        viewer = None

    dataset = EuRoCDataset(args.path)
    dataset.set_starttime(offset=40.)   # start from static state


    img_queue = Queue()
    imu_queue = Queue()
    # gt_queue = Queue()

    config = ConfigEuRoC()
    msckf_vio = VIO(config, img_queue, imu_queue, viewer=viewer)


    duration = float('inf')
    ratio = 0.4  # make it smaller if image processing and MSCKF computation is slow
    imu_publisher = DataPublisher(
        dataset.imu, imu_queue, duration, ratio)
    img_publisher = DataPublisher(
        dataset.stereo, img_queue, duration, ratio)

    now = time.time()
    imu_publisher.start(now)
    img_publisher.start(now)

    imu_publisher.publish_thread.join()
    img_publisher.publish_thread.join()

    msckf_vio.img_thread.join()
    msckf_vio.imu_thread.join()
    msckf_vio.vio_thread.join()

    if viewer is not None and hasattr(viewer, 'has_data') and viewer.has_data():
        output_dir = os.path.join(os.path.dirname(__file__), 'imgs')
        dataset_name = os.path.basename(os.path.normpath(args.path))
        output_path = os.path.join(output_dir, f'{dataset_name}_trajectory.png')
        saved_path = viewer.save(output_path)
        if saved_path is not None:
            print(f'Trajectory plot saved to: {saved_path}')

        if hasattr(viewer, 'save_with_ground_truth'):
            T_cam0_imu = np.linalg.inv(config.T_imu_cam0)
            t_cam0_imu = T_cam0_imu[:3, 3]
            t_min = viewer.timestamps[0] if viewer.timestamps else None
            t_max = viewer.timestamps[-1] if viewer.timestamps else None
            gt_pts = ground_truth_cam0_trajectory(
                dataset, t_cam0_imu, t_min=t_min, t_max=t_max)
            gt_path = os.path.join(
                output_dir, f'{dataset_name}_trajectory_with_gt.png')
            gt_saved = viewer.save_with_ground_truth(gt_path, gt_pts)
            if gt_saved is not None:
                print(f'Trajectory with ground truth saved to: {gt_saved}')
            elif len(gt_pts) < 2:
                print(
                    'Skipping ground-truth overlay plot: need at least two GT '
                    'samples in the estimated time window (check dataset path '
                    'and state_groundtruth_estimate0/data.csv).')

            from trajectory_eval import (
                compute_ate_se3,
                export_rpg_result_folder,
                ground_truth_cam0_stamped_poses,
                ground_truth_cam0_timeseries,
                print_ate_summary,
                save_ate_figure,
            )

            t_est = np.asarray(viewer.timestamps, dtype=float)
            p_est = np.asarray(viewer.positions, dtype=float)
            if (
                len(t_est) >= 3
                and len(p_est) == len(t_est)
                and len(gt_pts) >= 2
                and t_min is not None
                and t_max is not None
            ):
                gt_ts, gt_p_series = ground_truth_cam0_timeseries(
                    dataset, t_cam0_imu, t_min=t_min, t_max=t_max)
                try:
                    metrics = compute_ate_se3(t_est, p_est, gt_ts, gt_p_series)
                    print_ate_summary(metrics)
                    ate_png = os.path.join(
                        output_dir, f'{dataset_name}_ate_error.png')
                    save_ate_figure(
                        ate_png,
                        t_est,
                        metrics['p_gt_interp'],
                        metrics['p_est_aligned'],
                        metrics['trans_errors'],
                        title=f'{dataset_name} — ATE after SE(3) alignment',
                    )
                    print(f'ATE / trajectory error figure saved to: {ate_png}')
                except (ValueError, np.linalg.LinAlgError) as exc:
                    print(f'ATE evaluation skipped: {exc}')
            else:
                print(
                    'ATE evaluation skipped: need >=3 estimates, matching '
                    'timestamps, and >=2 GT samples in the run window.'
                )

            if args.export_rpg and len(viewer.timestamps) > 0 and t_min is not None:
                r_imu_cam0 = config.T_imu_cam0[:3, :3]
                gt_ts_f, gt_p_f, gt_q_f = ground_truth_cam0_stamped_poses(
                    dataset, t_cam0_imu, r_imu_cam0, t_min=t_min, t_max=t_max)
                rpg_dir = os.path.join(
                    os.path.dirname(__file__),
                    'rpg_eval_export',
                    dataset_name,
                )
                if len(gt_ts_f) > 0 and len(viewer.rotations) == len(p_est):
                    export_rpg_result_folder(
                        rpg_dir,
                        t_est,
                        p_est,
                        viewer.rotations,
                        gt_ts_f,
                        gt_p_f,
                        gt_q_f,
                        align_type='se3',
                        align_num_frames=-1,
                    )
                    print(
                        'RPG trajectory evaluation folder written to:\n'
                        f'  {rpg_dir}\n'
                        'Run (Python 2 in their repo, or adapt scripts):\n'
                        '  python2 scripts/analyze_trajectory_single.py <folder>'
                    )
                else:
                    print('RPG export skipped: missing GT stamps or rotation log.')

            if args.video and len(gt_pts) >= 2:
                mp4_path = os.path.join(os.path.dirname(__file__), 'Output.mp4')
                vpath = viewer.save_trajectory_video(mp4_path, gt_points=gt_pts)
                if vpath:
                    print(f'Trajectory video saved to: {vpath}')