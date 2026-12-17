#!/usr/bin/env python3
"""Headless demo for OmniColor's adaptive voxelization.

Builds a synthetic indoor scene (floor, four walls, a box, a sphere and an
unstructured clutter blob) with known per-point labels, writes it as a PCD,
runs the upstream ``adaptive_voxel`` binary on it and checks the planes it
extracts (``color.pcd``, one random colour per merged plane):

* recall of the room-scale planar surfaces (floor, walls); the small box is
  reported but not checked: with 10 m root voxels and the "middle eigenvalue
  > 0.01" test, leaves smaller than about 0.35 m are never accepted as planes,
* rejection of the unstructured clutter,
* flatness (RMS of the point-to-plane residual) of every extracted plane that
  lies on a ground-truth plane (sphere patches are reported separately).

Prints ``[demo] RESULT: PASS`` or ``[demo] RESULT: FAIL``. Outputs go to
``$OMNICOLOR_OUT`` if set, otherwise to a fresh temporary directory.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

NOISE = 0.01  # m, Gaussian range noise
MIN_RECALL = 0.85  # per room-scale plane (floor, walls)
MAX_CLUTTER_FP = 0.10  # fraction of clutter points labelled planar
MAX_PLANE_RMS = 0.05  # m, = sqrt(eigen_threshold 0.0025), the method's own planarity bound
N_CHECKED = 5  # surfaces 0..4 (floor, walls) are checked; the 2 m box is reported only


def rect(rng, n, origin, u, v):
    """n uniform samples of the rectangle origin + a*u + b*v, a, b in [0, 1]."""
    ab = rng.random((n, 2))
    return np.asarray(origin) + ab[:, :1] * np.asarray(u) + ab[:, 1:] * np.asarray(v)


def make_scene(rng):
    """Return (points Nx3, labels N); label >= 0 is a plane id, -1 sphere, -2 clutter."""
    parts = [
        ("floor", rect(rng, 30000, (1, 1, 0.5), (18, 0, 0), (0, 18, 0))),
        ("wall x=1.5", rect(rng, 8000, (1.5, 1, 0.5), (0, 18, 0), (0, 0, 4))),
        ("wall x=18.5", rect(rng, 8000, (18.5, 1, 0.5), (0, 18, 0), (0, 0, 4))),
        ("wall y=1.5", rect(rng, 8000, (1, 1.5, 0.5), (18, 0, 0), (0, 0, 4))),
        ("wall y=18.5", rect(rng, 8000, (1, 18.5, 0.5), (18, 0, 0), (0, 0, 4))),
        ("box top", rect(rng, 2000, (4, 4, 1.5), (2, 0, 0), (0, 2, 0))),
        ("box side x=4", rect(rng, 1000, (4, 4, 0.5), (0, 2, 0), (0, 0, 1))),
        ("box side x=6", rect(rng, 1000, (6, 4, 0.5), (0, 2, 0), (0, 0, 1))),
        ("box side y=4", rect(rng, 1000, (4, 4, 0.5), (2, 0, 0), (0, 0, 1))),
        ("box side y=6", rect(rng, 1000, (4, 6, 0.5), (2, 0, 0), (0, 0, 1))),
    ]
    names = [name for name, _ in parts]
    pts = [p for _, p in parts]
    labels = [np.full(len(p), i) for i, (_, p) in enumerate(parts)]

    d = rng.normal(size=(4000, 3))
    sphere = np.array([14.0, 6.0, 2.5]) + d / np.linalg.norm(d, axis=1, keepdims=True)
    pts.append(sphere)
    labels.append(np.full(len(sphere), -1))

    clutter = np.array([12.0, 12.0, 0.7]) + rng.random((3000, 3)) * np.array([3.0, 3.0, 2.5])
    pts.append(clutter)
    labels.append(np.full(len(clutter), -2))

    xyz = np.vstack(pts)
    xyz += rng.normal(scale=NOISE, size=xyz.shape)
    return xyz.astype(np.float32), np.concatenate(labels), names


def write_pcd(path, xyz):
    rgb = np.full(len(xyz), (200 << 16) | (200 << 8) | 200, dtype=np.uint32)
    rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    rec["x"], rec["y"], rec["z"], rec["rgb"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], rgb
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\n"
        "FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
        f"WIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA binary\n"
    )
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def read_pcd(path):
    """Minimal binary/ascii PCD reader returning a numpy structured array."""
    with open(path, "rb") as f:
        meta = {}
        while True:
            line = f.readline().decode("ascii").strip()
            if not line or line.startswith("#"):
                continue
            key, _, val = line.partition(" ")
            meta[key] = val.split()
            if key == "DATA":
                break
        body = f.read()
    tmap = {("F", "4"): "<f4", ("F", "8"): "<f8", ("U", "4"): "<u4", ("U", "1"): "u1",
            ("I", "4"): "<i4", ("U", "2"): "<u2", ("I", "2"): "<i2", ("I", "1"): "i1"}
    fields = []
    for i, (name, size, typ, cnt) in enumerate(zip(meta["FIELDS"], meta["SIZE"], meta["TYPE"], meta["COUNT"])):
        dt = tmap[(typ, size)]
        fields.append((name if name != "_" else f"_pad{i}", dt, (int(cnt),)) if int(cnt) > 1
                      else (name if name != "_" else f"_pad{i}", dt))
    dtype = np.dtype(fields)
    n = int(meta["POINTS"][0])
    if meta["DATA"][0] == "binary":
        return np.frombuffer(body[: n * dtype.itemsize], dtype=dtype, count=n)
    rows = np.loadtxt(body.decode("ascii").splitlines(), ndmin=2)
    out = np.zeros(n, dtype=dtype)
    for j, name in enumerate(dtype.names):
        out[name] = rows[:, j]
    return out


def plane_rms(p):
    c = p - p.mean(axis=0)
    w = np.linalg.eigvalsh(c.T @ c / len(p))
    return float(np.sqrt(max(w[0], 0.0)))


def main():
    out_dir = os.environ.get("OMNICOLOR_OUT") or tempfile.mkdtemp(prefix="omnicolor_demo_")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    xyz, labels, names = make_scene(rng)
    in_pcd = os.path.join(out_dir, "scene.pcd")
    write_pcd(in_pcd, xyz)
    print(f"[demo] synthetic scene: {len(xyz)} points, {len(names)} planar surfaces, "
          f"{np.sum(labels == -1)} sphere points, {np.sum(labels == -2)} clutter points -> {in_pcd}")

    exe = shutil.which("adaptive_voxel") or "adaptive_voxel"
    t0 = time.time()
    proc = subprocess.run([exe, in_pcd], cwd=out_dir, capture_output=True, text=True, check=False)
    wall = time.time() - t0
    tail = [ln for ln in proc.stdout.splitlines() if ln.startswith(("load", "Adaptive", "adaptive"))]
    for ln in tail:
        print(f"[adaptive_voxel] {ln}")
    out_pcd = os.path.join(out_dir, "color.pcd")
    if proc.returncode != 0 or not os.path.exists(out_pcd):
        print(proc.stderr[-2000:])
        print(f"[demo] adaptive_voxel failed (exit {proc.returncode})")
        print("[demo] RESULT: FAIL")
        return 1

    res = read_pcd(out_pcd)
    print(f"[demo] adaptive_voxel exit 0 in {wall:.2f} s wall; color.pcd: {len(res)} planar points")
    out_xyz = np.stack([res["x"], res["y"], res["z"]], axis=1).astype(np.float32)
    # Output coordinates are the input float32 values round-tripped through double: match exactly.
    index = {row.tobytes(): i for i, row in enumerate(xyz)}
    hit = np.array([index.get(row.tobytes(), -1) for row in out_xyz])
    unmatched = int(np.sum(hit < 0))
    planar = np.zeros(len(xyz), dtype=bool)
    planar[hit[hit >= 0]] = True

    ok = unmatched == 0
    print(f"[demo] output points not found in input: {unmatched}")
    for i, name in enumerate(names):
        m = labels == i
        r = planar[m].mean()
        checked = i < N_CHECKED
        if checked:
            ok &= r >= MIN_RECALL
        print(f"[demo]   {name:<13} recall {r:6.3f} ({planar[m].sum()}/{m.sum()})"
              f"{'' if checked else '  (informative)'}")
    fp = planar[labels == -2].mean()
    sph = planar[labels == -1].mean()
    ok &= fp <= MAX_CLUTTER_FP
    print(f"[demo]   clutter blob   labelled planar {fp:6.3f} (max {MAX_CLUTTER_FP})")
    print(f"[demo]   sphere r=1 m   labelled planar {sph:6.3f} (informative: locally flat patches)")

    key = res["rgb"].view(np.uint32) if res["rgb"].dtype != np.uint32 else res["rgb"]
    colours, inv = np.unique(key, return_inverse=True)
    out_lab = labels[np.maximum(hit, 0)]
    rms_flat, rms_sphere = [], []
    for k in range(len(colours)):
        sel = inv == k
        val = plane_rms(out_xyz[sel].astype(np.float64))
        (rms_flat if np.mean(out_lab[sel] >= 0) > 0.5 else rms_sphere).append(val)
    worst = max(rms_flat) if rms_flat else float("inf")
    ok &= worst <= MAX_PLANE_RMS
    print(f"[demo] {len(colours)} distinct plane colours: {len(rms_flat)} on ground-truth planes "
          f"(worst RMS residual {worst:.4f} m, max {MAX_PLANE_RMS}), {len(rms_sphere)} on the sphere "
          f"(worst RMS {max(rms_sphere, default=0.0):.4f} m)")
    print(f"[demo] outputs in {out_dir}")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
