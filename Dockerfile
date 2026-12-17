# OmniColor (ICRA 2024) - adaptive voxelization (the only code released so far).
#
# The repository currently ships only adaptive_voxelization/: an octree-based adaptive
# voxelization that splits a coloured point cloud (PCD, PointXYZRGB) into 10 m voxels,
# recursively subdivides each voxel until its points form a plane (smallest covariance
# eigenvalue < 0.0025), merges coplanar leaves and writes color.pcd with one random colour
# per plane. The global camera pose optimization of the paper is not in the repository.
#
# Build:   docker build -t osrr/liubonan123__omnicolor:demo .
#
# Run the headless demo (synthetic room scene with known planes -> adaptive_voxel ->
# checks plane recall / clutter rejection, prints "[demo] RESULT: PASS|FAIL"):
#          docker run --rm osrr/liubonan123__omnicolor:demo
#
# Run on your own cloud (any PCD with x y z [rgb] fields); color.pcd is written to /out:
#          docker run --rm -v /path/to/clouds:/data:ro -v "$PWD/out":/out -w /out \
#              osrr/liubonan123__omnicolor:demo adaptive_voxel /data/my_cloud.pcd
#
# CPU only; no GPU, no network access at run time.

FROM ubuntu:20.04

ARG MAKE_JOBS=3
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake \
        libpcl-dev libopencv-dev libeigen3-dev libceres-dev \
        python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*

COPY . /omnicolor
WORKDIR /omnicolor

# Out-of-source build; the CMakeLists puts the binary in adaptive_voxelization/bin/.
RUN cmake -S adaptive_voxelization -B /tmp/build-av \
    && cmake --build /tmp/build-av -j"${MAKE_JOBS}" \
    && install -m 0755 adaptive_voxelization/bin/adaptive_voxel /usr/local/bin/adaptive_voxel \
    && rm -rf /tmp/build-av adaptive_voxelization/bin

RUN useradd --create-home --shell /bin/bash omni
USER omni

CMD ["python3", "/omnicolor/docker/run_demo.py"]
