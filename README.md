# Visual-inertial odometry

Two experiments estimate motion from camera and inertial measurements. The classical experiment runs a stereo multi-state constraint Kalman filter (MSCKF) on EuRoC. The learning experiment compares vision-only, IMU-only, and fused networks on a separate synthetic trajectory dataset.

## Classical pipeline: stereo MSCKF on EuRoC

![EuRoC MH_01_easy: estimated trajectory aligned to Vicon ground truth, and translation error over time](docs/portfolio/euroc-mh01-ate.png)

*EuRoC `MH_01_easy`. After SE(3) alignment, the estimate overlays the Vicon ground truth. The translation error stays between about 0.01 and 0.16 m over the 143 s of the run.*

The [stereo pipeline](Code/vio.py) tracks features across synchronized stereo frames and propagates the state with IMU measurements. It then updates the filter with the multi-view feature constraints. The [raw estimated trajectory](Code/imgs/MH_01_easy_trajectory.png) is saved before alignment.

```sh
python -m pip install numpy scipy opencv-python matplotlib
cd Code
python vio.py --plot --path path/to/EuRoC/MH_01_easy
```

The [evaluation utility](Code/trajectory_eval.py) and the [original project notes](Code/README.md) explain the dataset and evaluation conventions.

## Learned pipeline: vision, IMU, and fusion networks

![RMSE absolute trajectory error for vision-only, IMU-only, and fused networks on three synthetic sequences](docs/portfolio/vio-ate-comparison.png)

[Phase 2](Code/Phase2) trains three models on rendered synthetic flight sequences: images only, IMU only, and both fused. The errors are metres, not centimetres. No input type is best on every sequence, and the fused model never beats the best single input. The classical filter and the learned models use different datasets, so their errors are not directly comparable. The chart values are in [`vio-ate-summary.csv`](docs/portfolio/vio-ate-summary.csv).

Vision-only trajectories and errors on six other sequences are in [`Code/Phase2/outputs`](Code/Phase2/outputs). Check the setup and data preprocessing before rerunning training.

## Credits

WPI team project by Mobeen Hameed and Lev Giffune. The classical implementation builds on the course starter and the upstream stereo MSCKF work credited in [Code/README.md](Code/README.md).

## Cluster jobs

Submit the shell scripts with sbatch from the repository root after activating the project environment. Supply your cluster account, partition and GPU settings at submission time. The resource requests in these scripts reflect the original training runs.
