#!/usr/bin/env python
"""Verify the complete TaoGS run on 4K_Actor1_Magic_2.

Checks every artefact of the pipeline and reports the quality metrics that
matter for this dataset: per-camera PSNR against the ground truth, the
foreground IoU under the white-background convention, and the topology events
that the motion stage logged.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WHITE = 250


def load_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB")).astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True,
                        help="output/taogs_magic2 directory")
    parser.add_argument("--log", type=Path, default=None,
                        help="pipeline log to scan for topology events")
    parser.add_argument("--frames", type=int, default=234)
    parser.add_argument("--cameras", type=int, default=4)
    args = parser.parse_args()

    work = args.work
    failures = []

    print("=" * 68)
    print("1. 预处理产物")
    print("=" * 68)
    visibility = work / "prepared" / "visibility.npz"
    if not visibility.exists():
        failures.append("prepared/visibility.npz 缺失")
        print("  缺失 visibility.npz")
    else:
        flow = np.load(visibility)["arr_0"]
        print(f"  visibility.npz: shape={flow.shape} dtype={flow.dtype} "
              f"({flow.nbytes / 1e6:.1f} MB)")
        cameras = sorted(int(p.stem) for p in (work / "prepared" / "camera_visibility").glob("*.npy"))
        # The visibility tensor is (frame_pairs, cameras, 81, 144).  magic2 has
        # a single camera per frame, the lilang rigs have 32, so the camera
        # axis is taken from the per-camera masks instead of being hardcoded.
        expected = (args.frames - 1, len(cameras), 81, 144)
        if flow.shape != expected:
            failures.append(f"visibility.npz 形状异常: {flow.shape}，期望 {expected}")
        new_visible = 100 * (flow == 0).mean()
        print(f"  新可见格子占比: {new_visible:.4f}%   始终可见: {100*(flow==255).mean():.4f}%")
        print(f"  单机位掩膜: {len(cameras)} 个, 机位号 {cameras[0]}..{cameras[-1]}")
        prepared = work / "prepared" / "image_white"
        counts = {f: len(list((prepared / str(f)).glob("*.png")))
                  for f in (0, args.frames // 2, args.frames - 1)}
        print(f"  image_white 抽检帧的机位数: {counts}")
        transforms = json.loads((prepared / "transforms.json").read_text())
        print(f"  transforms.json: {len(transforms['frames'])} 机位 "
              f"{transforms['frames'][0]['w']}x{transforms['frames'][0]['h']}")
        if len(transforms["frames"]) != len(cameras):
            failures.append("transforms.json 机位数与掩膜数不一致")
        sample = load_rgb(prepared / "0" / transforms["frames"][0]["file_path"])
        print(f"  样例图 {sample.shape}  白底背景 {100*np.all(sample>=WHITE,axis=-1).mean():.2f}%")

    print()
    print("=" * 68)
    print("2. 训练检查点")
    print("=" * 68)
    for stage, path in (("motion", work / "run" / "motion" / "track" / "ckt"),
                        ("appearance", work / "run" / "appearance" / "ckt")):
        if not path.exists():
            failures.append(f"{stage} 检查点目录缺失")
            print(f"  {stage}: 目录缺失")
            continue
        points = sorted(int(re.search(r"point_cloud_(-?\d+)\.ply", p.name).group(1))
                        for p in path.glob("point_cloud_*.ply"))
        topo = len(list(path.parent.glob("topo/*.ply")))
        print(f"  {stage}: {len(points)} 个检查点 (帧 {points[0]}..{points[-1]})  topo 文件 {topo}")
        if stage == "motion":
            print(f"    末帧点云数: {points[-1]}")

    print()
    print("=" * 68)
    print("3. 渲染产物与质量")
    print("=" * 68)
    render_dir = work / "render" / "render"
    gt_dir = work / "render" / "gt"
    if not render_dir.exists():
        failures.append("render/ 缺失")
        print("  render/ 缺失")
    else:
        renders = sorted(render_dir.glob("*.png"))
        gts = sorted(gt_dir.glob("*.png"))
        print(f"  render: {len(renders)} 张   gt: {len(gts)} 张   (期望 {args.frames*args.cameras})")
        manifest = work / "render" / "manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text())
            print(f"  manifest: stage={data.get('stage')} frames={data.get('frame_range')} "
                  f"cameras={data.get('camera_ids')} images={data.get('rendered_images')}")
        if len(renders) != args.frames * args.cameras:
            failures.append(f"渲染数量 {len(renders)} != 期望 {args.frames*args.cameras}")

        per_camera = {}
        for path in renders:
            name = path.name
            camera = int(name.rsplit("_", 1)[1].split(".")[0])
            gt_path = gt_dir / name
            if not gt_path.exists():
                failures.append(f"gt 缺失: {name}")
                continue
            r, g = load_rgb(render_dir / name), load_rgb(gt_dir / name)
            mse = ((r - g) ** 2).mean()
            psnr = float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
            mr = np.any(r < WHITE, axis=-1)
            mg = np.any(g < WHITE, axis=-1)
            union = (mr | mg).sum()
            iou = 100.0 * (mr & mg).sum() / union if union else 100.0
            slot = per_camera.setdefault(camera, {"psnr": [], "iou": []})
            slot["psnr"].append(psnr)
            slot["iou"].append(iou)

        print(f"\n  {'机位':>4} {'PSNR(dB)':>12} {'前景IoU':>10}")
        for camera in sorted(per_camera):
            psnrs = per_camera[camera]["psnr"]
            ious = per_camera[camera]["iou"]
            print(f"  {camera:>4} {np.mean(psnrs):>12.2f} {np.mean(ious):>9.2f}%")
        if per_camera:
            allp = [v for s in per_camera.values() for v in s["psnr"]]
            alli = [v for s in per_camera.values() for v in s["iou"]]
            print(f"  {'总体':>4} {np.mean(allp):>12.2f} {np.mean(alli):>9.2f}%")

    print()
    print("=" * 68)
    print("4. 拓扑事件")
    print("=" * 68)
    if args.log and args.log.exists():
        text = args.log.read_text(errors="replace")
        added = re.findall(r"EDGS added new points: (\d+)", text)
        knn = re.findall(r"Extended k-NN graph: Added (\d+)", text)
        print(f"  EDGS added new points 事件: {len(added)} 次, 合计 {sum(int(x) for x in added)} 点")
        print(f"  Extended k-NN 事件: {len(knn)} 次")
        topo = sorted((work / "run" / "motion" / "track" / "topo").glob("*.ply"))
        print(f"  topo/ 帧文件: {len(topo)}")
    else:
        print("  (未提供日志)")

    print()
    print("=" * 68)
    if failures:
        print(f"验收失败 ({len(failures)} 项):")
        for item in failures:
            print("  -", item)
        return 1
    print("验收通过：全部产物完整")
    return 0


if __name__ == "__main__":
    sys.exit(main())
