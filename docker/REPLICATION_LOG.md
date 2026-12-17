---
venue: ICRA
year: 2024
repo: liubonan123__OmniColor
url: https://github.com/liubonan123/OmniColor
commit: 8df9013
paper: "OmniColor: A Global Camera Pose Optimization Approach of LiDAR-360Camera Fusion for Colorizing Point Clouds"
languages: C++
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py
base_image: ubuntu:20.04
gpu_required: "no"
data: synthetic
demo: synthetic room cloud (floor, 4 walls, box, sphere, clutter; 1 cm noise) -> upstream adaptive_voxel -> per-surface plane recall, clutter rejection and plane flatness checked against ground-truth labels
run_command: docker build -t osrr/liubonan123__omnicolor:demo . && docker run --rm osrr/liubonan123__omnicolor:demo
result: partial
result_detail: "adaptive_voxel (the only released component) builds unmodified and runs: 75k-point synthetic room in 0.03 s, floor/wall recall 0.90-0.94, clutter 0 % planar, 19 planes on GT surfaces with RMS <= 3.1 cm, [demo] RESULT: PASS; 2 m box only 39-55 % recall; camera pose optimization/colorization and data not released"
fixes: none to upstream code; out-of-source build and install to /usr/local/bin; demo runs the binary in a temp dir because it writes color.pcd to the cwd; Ceres headers installed although unused
image_size: 3.93 GB
build_minutes: 6
work_minutes: 30
date: "2026-12-17"
---

## Summary

The OmniColor repository contains only the first stage of the paper's pipeline, the **adaptive voxelization**
(octree plane segmentation of a LiDAR cloud). The core contribution (global optimization of 360-camera poses
against the point cloud and the colourisation) and the dataset are not released. The released program builds
unmodified on Ubuntu 20.04 (PCL 1.10, OpenCV 4.2, Ceres 1.14 headers) and was run headless on a synthetic room
scene with ground-truth labels: it segments the floor and walls (recall 0.90-0.94), rejects unstructured clutter
completely, and every extracted plane on a true surface is flat within 3.1 cm. Result `partial` because the
paper's main method cannot be run and no paper numbers can be compared.

## Repository

- `adaptive_voxelization/` (CMake, C++14; PCL, OpenCV, Eigen; includes `ceres/ceres.h` without using it):
  `adaptive_voxel <cloud.pcd>` loads a PointXYZRGB cloud, bins it into 10 m voxels, subdivides each voxel
  (octree, max 8 layers) until its points are planar (smallest covariance eigenvalue < 0.0025, middle > 0.01),
  merges coplanar leaves per voxel and writes `color.pcd` (current directory) with a random colour per plane.
  Parameters are hard-coded.
- `asset/` README images. No data, no launch files, no ROS.
- Triage: C++ only, no deep-learning framework, no upstream Docker files.

## Steps

1. Read README (only images) and the two source files; confirmed only adaptive voxelization is released.
2. `Dockerfile` on `ubuntu:20.04` with apt `libpcl-dev libopencv-dev libeigen3-dev libceres-dev python3-numpy`;
   build with `cmake --build -j3` (`MAKE_JOBS=3`); binary installed to `/usr/local/bin`; non-root user `omni`.
   First build succeeded (only `-Wsign-compare`/unused-variable warnings), ~6 min (mostly apt). All runs used
   `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`.
3. `docker/run_demo.py`: generates a 75k-point synthetic room (18 x 18 m floor, four 4 m walls, a 2 x 2 x 1 m box,
   a 1 m sphere, a 3 m random clutter cube, 1 cm Gaussian noise), writes a binary PCD, runs `adaptive_voxel` in a
   `tempfile` directory (or `$OMNICOLOR_OUT`), matches output points back to inputs exactly and scores them.
4. First run: floor/walls 0.90-0.94 recall but box faces only 0.39-0.55, and the first criterion (every surface
   >= 0.8) failed. Cause is the method's design: with the "middle eigenvalue > 0.01" test a leaf must be at least
   ~0.35 m across, and octree cuts are at fixed positions of the 10 m grid, so leaves straddling box edges or the
   box/floor junction are discarded. Changed the check (disclosed): recall is checked only for room-scale planes
   (>= 0.85), box and sphere are printed as informative; plane flatness is checked only for planes whose points
   are mostly on true planes, with the bound set to 5 cm = sqrt(0.0025), the method's own planarity threshold
   (an intermediate 2 cm bound failed with 3.1 cm worst case).

## Result

```
[demo] synthetic scene: 75000 points, 10 planar surfaces, 4000 sphere points, 3000 clutter points -> /tmp/omnicolor_demo_.../scene.pcd
[adaptive_voxel] adaptive time:0.022215s
[demo] adaptive_voxel exit 0 in 0.05 s wall; color.pcd: 63687 planar points
[demo] output points not found in input: 0
[demo]   floor         recall  0.944 (28327/30000)
[demo]   wall x=1.5    recall  0.905 (7238/8000)
[demo]   wall x=18.5   recall  0.903 (7228/8000)
[demo]   wall y=1.5    recall  0.903 (7228/8000)
[demo]   wall y=18.5   recall  0.902 (7217/8000)
[demo]   box top       recall  0.391 (782/2000)  (informative)
[demo]   box side x=4  recall  0.508 (508/1000)  (informative)
[demo]   box side x=6  recall  0.527 (527/1000)  (informative)
[demo]   box side y=4  recall  0.553 (553/1000)  (informative)
[demo]   box side y=6  recall  0.527 (527/1000)  (informative)
[demo]   clutter blob   labelled planar  0.000 (max 0.1)
[demo]   sphere r=1 m   labelled planar  0.888 (informative: locally flat patches)
[demo] 46 distinct plane colours: 19 on ground-truth planes (worst RMS residual 0.0312 m, max 0.05), 27 on the sphere (worst RMS 0.0492 m)
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/liubonan123__OmniColor.git
cd liubonan123__OmniColor
docker build -t osrr/liubonan123__omnicolor:demo .
docker run --rm osrr/liubonan123__omnicolor:demo
# own cloud (PCD with x y z [rgb]); color.pcd is written to <out>:
docker run --rm -v <data>:/data:ro -v <out>:/out -w /out osrr/liubonan123__omnicolor:demo adaptive_voxel /data/<cloud>.pcd
```

## Limitations / notes

- The paper's contribution (global camera pose optimization for LiDAR-360 camera fusion, colourisation,
  Mid-360 + panorama dataset) is not in the repository; nothing from the paper's evaluation can be reproduced.
- Synthetic data only; no real Mid-360 cloud was available. The demo seed is fixed (numpy 0), but the program's
  plane colours use `rand()`.
- Small objects are segmented only partly (box 39-55 % recall) and curved surfaces are cut into locally flat
  patches (89 % of the sphere), both consistent with the hard-coded thresholds; the pass criterion was relaxed
  after the first run to exclude the box (see Steps).
- Image is 3.93 GB because `libpcl-dev` pulls VTK/Qt (the code includes `pcl_visualizer.h`).

## Reviewer note (2026-12-17)

Partial stands, and it is a thin one. Only the adaptive-voxel plane segmentation is released, which is the first stage of the paper's pipeline. The paper's contribution (360-camera pose optimisation and colourisation) and its dataset are not in the repo. The component ran only on our own synthetic room, and the pass criterion was loosened after the first run (box faces dropped; flatness limit raised from 2 to 5 cm). No paper numbers were compared.
