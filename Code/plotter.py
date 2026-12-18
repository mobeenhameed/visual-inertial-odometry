import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation


class TrajectoryPlotter(object):
    def __init__(self, title='MSCKF Trajectory'):
        self.title = title
        self.positions = []
        self.timestamps = []
        self.rotations = []

    def update_image(self, image):
        # Kept for interface compatibility with existing viewer calls.
        return

    def add_pose(self, pose, timestamp=None):
        self.update_pose(pose, timestamp)

    def update_pose(self, pose, timestamp=None):
        if pose is None:
            return

        pose_matrix = self._to_matrix(pose)
        self.positions.append(pose_matrix[:3, 3].copy())
        self.rotations.append(pose_matrix[:3, :3].copy())
        if timestamp is not None:
            self.timestamps.append(float(timestamp))

    def has_data(self):
        return len(self.positions) > 0

    def save(self, output_path):
        if not self.has_data():
            return None

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        points = np.asarray(self.positions)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            linewidth=1.2,
            color='#0d47a1',
            label='Estimate',
        )
        ax.scatter(
            points[-1, 0],
            points[-1, 1],
            points[-1, 2],
            s=30,
            color='#0d47a1',
        )

        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
        ax.set_title(self.title)
        ax.legend(loc='upper right', fontsize=8)
        self._set_axes_equal(ax, points)
        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path

    def save_with_ground_truth(self, output_path, gt_points):
        """
        Same 3D style as save(), plus ground truth polyline in red (same axes limits).
        """
        if not self.has_data():
            return None
        gt = np.asarray(gt_points)
        if gt.size == 0 or gt.shape[0] < 2:
            return None

        points = np.asarray(self.positions)
        combined = np.vstack([points, gt])

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            linewidth=1.4,
            color='#0d47a1',
            label='Estimate',
        )
        ax.scatter(
            points[-1, 0],
            points[-1, 1],
            points[-1, 2],
            s=36,
            color='#0d47a1',
            edgecolors='#001a4d',
            linewidths=0.4,
        )
        ax.plot(
            gt[:, 0],
            gt[:, 1],
            gt[:, 2],
            linewidth=1.4,
            color='#f06292',
            label='Ground truth (Vicon)',
        )
        ax.scatter(
            gt[-1, 0],
            gt[-1, 1],
            gt[-1, 2],
            s=36,
            color='#f06292',
            edgecolors='#880e4f',
            linewidths=0.4,
        )

        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
        ax.set_title(self.title)
        ax.legend(loc='upper right', fontsize=8)
        self._set_axes_equal(ax, combined)
        fig.tight_layout()
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        return output_path

    def show(self):
        if not self.has_data():
            return

        points = np.asarray(self.positions)
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            linewidth=1.2,
            color='#0d47a1',
        )
        ax.scatter(
            points[-1, 0],
            points[-1, 1],
            points[-1, 2],
            s=30,
            color='#0d47a1',
        )
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
        ax.set_title(self.title)
        self._set_axes_equal(ax, points)
        fig.tight_layout()
        plt.show()

    def save_trajectory_video(self, output_path, gt_points=None, fps=15):
        """
        MP4 of the 3D trajectory growing over time (estimate in blue; optional GT in pink).
        Requires ffmpeg in PATH for matplotlib's FFMpegWriter.
        """
        if not self.has_data():
            return None

        points = np.asarray(self.positions)
        gt = None
        if gt_points is not None:
            gt = np.asarray(gt_points)
            if gt.size == 0 or gt.shape[0] < 2:
                gt = None

        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

        combined = points if gt is None else np.vstack([points, gt])
        n = len(points)
        # At most ~400 update frames to keep file size reasonable
        idxs = np.linspace(0, n - 1, num=min(n, 400), dtype=int)
        idxs = np.unique(idxs)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        (est_line,) = ax.plot([], [], [], color='#0d47a1', linewidth=1.4, label='Estimate')
        (gt_line,) = ax.plot([], [], [], color='#f06292', linewidth=1.2, label='Ground truth')
        if gt is None:
            gt_line.set_visible(False)

        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
        ax.set_title(self.title)
        ax.legend(loc='upper right', fontsize=8)

        c = (combined.min(0) + combined.max(0)) * 0.5
        span = float(np.max(combined.max(0) - combined.min(0)))
        r = max(span * 0.55, 0.5)
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)

        def init():
            est_line.set_data([], [])
            est_line.set_3d_properties([])
            if gt is not None:
                gt_line.set_data(gt[:, 0], gt[:, 1])
                gt_line.set_3d_properties(gt[:, 2])
            return est_line, gt_line

        def update(k):
            sl = slice(0, k + 1)
            est_line.set_data(points[sl, 0], points[sl, 1])
            est_line.set_3d_properties(points[sl, 2])
            return est_line, gt_line

        anim = animation.FuncAnimation(
            fig,
            update,
            frames=idxs,
            init_func=init,
            interval=1000.0 / fps,
            blit=False,
        )

        try:
            import matplotlib as mpl

            try:
                import imageio_ffmpeg

                exe = imageio_ffmpeg.get_ffmpeg_exe()
                if exe:
                    mpl.rcParams['animation.ffmpeg_path'] = exe
            except ImportError:
                pass

            writer = animation.FFMpegWriter(fps=fps, metadata={'title': self.title})
            anim.save(output_path, writer=writer, dpi=120)
        except (ValueError, RuntimeError, OSError) as exc:
            plt.close(fig)
            hint = (
                'Install ffmpeg and add it to PATH, or run: pip install imageio-ffmpeg '
                '(bundled ffmpeg for Matplotlib). On Windows: winget install Gyan.FFmpeg'
            )
            print(
                'Could not write trajectory video (MP4 encoding needs ffmpeg).\n'
                f'  Reason: {exc}\n'
                f'  {hint}'
            )
            return None
        plt.close(fig)
        return output_path

    def _to_matrix(self, pose):
        if hasattr(pose, 'matrix'):
            mat = pose.matrix()
        else:
            mat = pose
        mat = np.asarray(mat)
        if mat.shape != (4, 4):
            raise ValueError(f'Expected a 4x4 pose matrix, got shape {mat.shape}.')
        return mat

    def _set_axes_equal(self, ax, points):
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        center = (mins + maxs) / 2.0
        radius = max(maxs - mins) * 0.5
        if radius < 1e-6:
            radius = 1.0

        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
