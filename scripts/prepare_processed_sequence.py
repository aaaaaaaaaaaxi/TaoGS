#!/usr/bin/env python3
"""Adapt an undistorted COLMAP sequence and compute real reverse-pair visibility.

All generated inputs live in a separate output directory. Camera completion
files permit restarting preprocessing without repeating finished cameras.
"""
import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement

from cotracker_infer import _load_model
from aggregate_flow_masks import _mask_from_pair
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.image_utils import composite_over_white, foreground_mask
from utils.point_budget import REFERENCE_CANVAS, content_box
from utils.sequence_utils import read_sequence_transforms, colmap_directory, colmap_reader


def load_transform_cameras(source):
    """Read the same OpenGL camera poses used by the training loader."""
    frames = read_sequence_transforms(source)['frames']
    cameras, images, paths = {}, [], {}
    for frame in frames:
        relative = Path(frame['file_path'])
        camera_id = int(relative.stem)
        if relative.is_absolute() or '..' in relative.parts or camera_id in cameras or camera_id < 0:
            raise ValueError(f'Invalid or duplicate camera path: {relative}')
        with_shape = cv2.imread(str(source / '0' / relative), cv2.IMREAD_UNCHANGED)
        if with_shape is None:
            raise FileNotFoundError(source / '0' / relative)
        h, w = with_shape.shape[:2]
        if (w, h) != (frame['w'], frame['h']):
            raise ValueError(f'Image/calibration size mismatch: {relative}')
        world_to_camera = np.linalg.inv(np.asarray(frame['transform_matrix']) @ np.diag([1,-1,-1,1]))
        cameras[camera_id] = SimpleNamespace(model='PINHOLE', width=w, height=h,
            params=[frame['fl_x'], frame['fl_y'], frame['cx'], frame['cy']])
        images.append(SimpleNamespace(name=relative.name, camera_id=camera_id,
                                      world_to_camera=world_to_camera))
        paths[camera_id] = relative
    if len(images) < 2:
        raise ValueError('At least two calibrated views are required')
    return cameras, sorted(images, key=lambda image: image.camera_id), paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--cotracker-root', type=Path, required=True)
    parser.add_argument('--frame-ed', type=int, help='Exclusive end frame')
    parser.add_argument('--input-format', choices=['auto', 'colmap', 'transforms'], default='auto')
    parser.add_argument('--camera-selection', type=Path,
                        help='Use only numeric camera IDs in this transforms JSON; calibration still comes from the selected input format')
    parser.add_argument('--preserve-aspect', action='store_true',
                        help='Resize the source frames with a uniform scale and pad the '
                             'remaining canvas with white instead of stretching them to the '
                             'output size.  A 4:3 source (4096x3000) would otherwise be '
                             'squashed into 16:9, which makes fl_x and fl_y differ and '
                             'distorts every track and correspondence computed on it.')
    parser.add_argument('--no-point-cloud', action='store_true',
                        help='Do not put a seed point cloud into the prepared dataset. '
                             'TaoGS initializes the first motion frame from EDGS '
                             'correspondences and every later frame from the previous '
                             'frame\'s checkpoint, so the COLMAP/DualGS points3d.ply is '
                             'not needed.  The dataset is then marked with a '
                             '"no_point_cloud" marker so the loader never falls back '
                             'to a random or a foreign seed cloud.')
    parser.add_argument('--canvas-width', type=int, default=1920,
                        help='Width of the prepared canvas.  With --preserve-aspect '
                             'the source is scaled uniformly into this canvas and the '
                             'leftover is padded with white, so a canvas with the aspect '
                             'ratio of the source needs no padding at all: the lilang '
                             'source is 4096x3000, so 2048x1500 is exactly half of it.')
    parser.add_argument('--canvas-height', type=int, default=1080,
                        help='Height of the prepared canvas (see --canvas-width).')
    parser.add_argument('--visibility-resolution', choices=['canvas', 'native'], default='canvas',
                        help='Resolution CoTracker runs at.  "canvas" uses the prepared '
                             'frames (the default).  "native" feeds the '
                             'untouched source frames, so the foreground mask keeps full '
                             'detail and the query points land on real pixels; the '
                             'visibility grid stays 81x144 and is mapped back into the '
                             'prepared canvas.  Note that CoTracker itself always '
                             'computes on its internal 384x512 model resolution, so this '
                             'improves the mask and the query placement, not the '
                             'internal features.')
    args = parser.parse_args()
    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    processed_colmap = (args.input_format != 'transforms'
                        and not (args.source / 'transforms.json').exists()
                        and (args.source / 'manifest.json').exists())
    if not processed_colmap:
        if args.frame_ed is None:
            parser.error('--frame-ed is required for a frame-directory sequence')
        end = args.frame_ed
        cameras, images, source_paths = load_transform_cameras(args.source)
    else:
        source_manifest = json.loads((args.source / 'manifest.json').read_text())
        if source_manifest['status'] != 'complete' or source_manifest['start'] != 0:
            raise ValueError('Expected a completed sequence starting at frame zero')
        available_end = int(source_manifest['end'])
        if source_manifest['frames'] != available_end:
            raise ValueError('Noncontiguous sequence')
        end = args.frame_ed if args.frame_ed is not None else available_end
        if end > available_end:
            raise ValueError('Requested frames exceed source manifest')
        loader_path = Path(__file__).resolve().parents[1] / 'scene/colmap_loader.py'
        spec = importlib.util.spec_from_file_location('colmap_loader_standalone', loader_path)
        colmap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(colmap)
        sparse = args.source / 'sparse/0'
        cameras = colmap.read_intrinsics_binary(str(sparse / 'cameras.bin'))
        images = sorted(colmap.read_extrinsics_binary(str(sparse / 'images.bin')).values(),
                        key=lambda image: int(Path(image.name).stem))
        source_paths = {int(Path(im.name).stem): Path('image_undistortion_white/images') / im.name
                        for im in images}
    if end < 2:
        raise ValueError('At least two frames are required')
    if args.camera_selection is not None:
        selected_frames = json.loads(args.camera_selection.read_text())['frames']
        selected_ids = [int(Path(frame['file_path']).stem) for frame in selected_frames]
        if len(selected_ids) != len(set(selected_ids)) or len(selected_ids) < 2:
            raise ValueError('Camera selection must contain at least two unique numeric IDs')
        available_ids = {int(Path(image.name).stem) for image in images}
        if not set(selected_ids).issubset(available_ids):
            raise ValueError(f'Selected cameras missing calibration: {set(selected_ids) - available_ids}')
        images = [image for image in images if int(Path(image.name).stem) in set(selected_ids)]
    if args.canvas_width < 16 or args.canvas_height < 16:
        raise ValueError('The canvas must be at least 16x16 pixels')
    width, height = args.canvas_width, args.canvas_height

    def layout(source_w, source_h):
        """Return (scale, content_w, content_h, pad_x, pad_y) for one camera.

        Without --preserve-aspect the source is stretched to the full canvas,
        exactly like before.  With it, a single uniform scale is used and the
        leftover canvas is padded with white, so square source pixels stay
        square and fl_x == fl_y.
        """
        if not args.preserve_aspect:
            return None
        scale = min(width / source_w, height / source_h)
        content_w = int(round(source_w * scale))
        content_h = int(round(source_h * scale))
        return scale, content_w, content_h, (width - content_w) // 2, (height - content_h) // 2

    frames = []
    canvas_geometry = None
    for image in images:
        camera = cameras[image.camera_id]
        if camera.model != 'PINHOLE':
            raise ValueError(f'Expected undistorted PINHOLE camera: {camera}')
        fx, fy, cx, cy = camera.params
        if not np.allclose([cx, cy], [camera.width / 2, camera.height / 2], atol=1e-4):
            raise ValueError(f'Noncentered principal point: {camera}')
        if not processed_colmap:
            world_to_camera = image.world_to_camera
        else:
            world_to_camera = np.eye(4)
            world_to_camera[:3, :3] = image.qvec2rotmat()
            world_to_camera[:3, 3] = image.tvec
        place = layout(camera.width, camera.height)
        # The geometry of the canvas, recorded so that the training stage can
        # scale its point budget with the subject area it has to cover.  The
        # reference box is what the same source would occupy on the reference
        # 1920x1080 canvas, i.e. the canvas the 20000-point default budget was
        # measured on.
        geometry = {
            'canvas_size': [width, height],
            'content_size': list(content_box((camera.width, camera.height),
                                              (width, height), args.preserve_aspect)),
            'content_offset': [0, 0] if place is None else [place[3], place[4]],
            'reference_canvas_size': list(REFERENCE_CANVAS),
            'reference_content_size': list(content_box((camera.width, camera.height),
                                                       REFERENCE_CANVAS,
                                                       args.preserve_aspect)),
        }
        if canvas_geometry is None:
            canvas_geometry = geometry
        elif geometry != canvas_geometry:
            raise ValueError(
                'All cameras must share one source resolution: camera %s needs %s, '
                'but camera %s needs %s'
                % (image.camera_id, geometry, images[0].camera_id, canvas_geometry))
        if place is None:
            scale_x, scale_y = width / camera.width, height / camera.height
        else:
            # Use the scale of the content box that is actually written out, so
            # that (u' - cx') / fl_x' reproduces (u - cx) / fl_x exactly on
            # both axes.  The two axes can differ by the rounding of the
            # content box (<0.1%), which is far below the anisotropy of a
            # stretched resize.
            scale_x = place[1] / camera.width
            scale_y = place[2] / camera.height
        # The source principal point is asserted to be centred, and the
        # rasteriser assumes a centred principal point as well, so the padded
        # canvas keeps cx = width/2 and cy = height/2.  With a uniform scale
        # the ray direction ((u - cx) / fl) is then identical to the source
        # one, so the images and the lens calibration stay consistent.
        frames.append(dict(file_path=image.name, w=width, h=height,
                           fl_x=float(fx * scale_x),
                           fl_y=float(fy * scale_y), cx=width/2, cy=height/2,
                           transform_matrix=(np.linalg.inv(world_to_camera) @
                                             np.diag([1, -1, -1, 1])).tolist()))
    if canvas_geometry is None:
        raise ValueError('No camera was prepared, so the dataset has no canvas geometry')
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = args.output / 'image_white'
    dataset.mkdir(exist_ok=True)

    # ------------------------------------------------------------------ cloud
    # Supply the actual calibration cloud, avoiding random fallback/source
    # writes.  A DualGS-style sequence ships a pre-baked points3d.ply, which is
    # the COLMAP sparse cloud of the DualGS run.  TaoGS does not use it: the
    # first motion frame is initialized from EDGS correspondences and every
    # later frame starts from the previous frame's checkpoint.  --no-point-cloud
    # therefore keeps that foreign seed cloud out of the prepared dataset, and
    # the marker tells the loader that no cloud is expected at all.
    point_cloud_source = 'none'
    marker = dataset / 'no_point_cloud'
    if args.no_point_cloud:
        print('No point cloud requested (--no-point-cloud): the dataset is seeded '
              'by EDGS, not by a DualGS/COLMAP cloud.', flush=True)
    elif (args.source / 'points3d.ply').exists():
        shutil.copy2(args.source / 'points3d.ply', dataset / 'points3d.ply')
        point_cloud_source = 'copied'
    elif not (args.source / 'transforms.json').exists():
        colmap = colmap_reader()
        sparse = colmap_directory(args.source)
        if (sparse / 'points3D.bin').exists():
            xyz, rgb, _ = colmap.read_points3D_binary(str(sparse / 'points3D.bin'))
        else:
            xyz, rgb, _ = colmap.read_points3D_text(str(sparse / 'points3D.txt'))
        cloud = np.zeros(len(xyz), dtype=[('x','f4'),('y','f4'),('z','f4'),
                                        ('nx','f4'),('ny','f4'),('nz','f4'),
                                        ('red','u1'),('green','u1'),('blue','u1')])
        for index, name in enumerate(('x', 'y', 'z')):
            cloud[name] = xyz[:, index]
        for index, name in enumerate(('red', 'green', 'blue')):
            cloud[name] = rgb[:, index]
        PlyData([PlyElement.describe(cloud, 'vertex')]).write(str(dataset / 'points3d.ply'))
        point_cloud_source = 'converted'
    else:
        print('The source has no points3d.ply and no COLMAP sparse model: '
              'continuing without a seed cloud (EDGS initializes the Gaussians).',
              flush=True)
    if point_cloud_source == 'none':
        marker.write_text(
            'This dataset intentionally carries no seed point cloud.\n'
            'TaoGS initializes the first motion frame from EDGS correspondences\n'
            'and every later frame from the previous frame checkpoint, so the\n'
            'loader must not fall back to random points or to a DualGS cloud.\n')
    elif marker.exists():
        marker.unlink()

    metadata = dict(source=str(args.source.resolve()), frame_interval=[0, end],
                    camera_ids=[int(Path(im.name).stem) for im in images],
                    image_size=[width, height], grid_size=81, reverse_pairs=True,
                    checkpoint=str(args.checkpoint.resolve()),
                    output_layout='image_white/frame/camera.png',
                    resize_mode='uniform_scale_padded' if args.preserve_aspect else 'stretch_to_canvas',
                    visibility_resolution=args.visibility_resolution,
                    source_paths={str(k): str(v) for k, v in source_paths.items()},
                    point_cloud=point_cloud_source,
                    canvas=canvas_geometry,
                    foreground_mask='alpha channel when present, else any RGB channel < 250')
    if args.camera_selection is not None:
        metadata['camera_selection'] = str(args.camera_selection.resolve())
    manifest_path = args.output / 'preprocess_manifest.json'
    if manifest_path.exists():
        # A manifest written by an older preparation simply carries fewer keys.
        # Every key it does have must still agree, so a dataset prepared with a
        # different canvas is never reused, but the new geometry keys may be
        # added to an existing dataset.
        stored = json.loads(manifest_path.read_text())
        if any(metadata.get(key) != value for key, value in stored.items()):
            raise ValueError('Existing preprocessing metadata differs')
    manifest_path.write_text(json.dumps(metadata, indent=2) + '\n')
    # The canvas geometry travels with the dataset, so that the training stage
    # can scale its point budget with the subject area it has to cover.
    (dataset / 'transforms.json').write_text(
        json.dumps(dict(frames=frames, canvas=canvas_geometry), indent=2) + '\n')
    for frame in range(end):
        (dataset / str(frame)).mkdir(parents=True, exist_ok=True)
    visibility_root = args.output / 'camera_visibility'
    visibility_root.mkdir(exist_ok=True)
    print(f'Preparing {len(images)} cameras, frames [0,{end}), output={args.output}', flush=True)
    model = _load_model(SimpleNamespace(cotracker_root=args.cotracker_root,
                        checkpoint=args.checkpoint, offline=True, use_v2_model=False),
                        torch.device('cuda'))
    for image in images:
        camera_id = int(Path(image.name).stem)
        completed = visibility_root / f'{camera_id}.npy'
        if completed.exists():
            saved = np.load(completed, mmap_mode='r')
            if saved.shape != (end - 1, 81, 144) or saved.dtype != np.uint8:
                raise ValueError(f'Invalid completed camera: {completed}')
            print(f'Camera {camera_id}: already complete', flush=True)
            continue
        camera = cameras[image.camera_id]
        masks = np.empty((end - 1, 81, 144), dtype=np.uint8)
        previous = None
        for frame in range(end):
            source_image = args.source / str(frame) / source_paths[camera_id]
            raw = cv2.imread(str(source_image), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.shape[:2] != (camera.height, camera.width):
                raise ValueError(f'Missing image or calibration size mismatch: {source_image}')
            if raw.ndim == 3 and raw.shape[2] == 4:
                # Alpha sequences store transparent pixels as black, which the
                # white-background heuristic would read as foreground.  Composite
                # them onto white and carry the alpha along as the foreground.
                alpha_native = raw[:, :, 3]
                bgr_native = composite_over_white(raw[:, :, :3], alpha_native)
            else:
                alpha_native = None
                bgr_native = raw if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)

            place = layout(camera.width, camera.height)
            if place is None:
                # The frame is stretched onto the whole canvas.  The mapping
                # from source pixels to canvas pixels is therefore different
                # on the two axes.
                content_w, content_h = width, height
                pad_x = pad_y = 0
                map_sx = width / camera.width
                map_sy = height / camera.height
            else:
                _scale, content_w, content_h, pad_x, pad_y = place
                map_sx = content_w / camera.width
                map_sy = content_h / camera.height
            map_ox, map_oy = float(pad_x), float(pad_y)

            # The prepared frame the training stages consume.
            if (content_w, content_h) == (camera.width, camera.height):
                bgr_canvas = bgr_native
                alpha_canvas = alpha_native
            else:
                resized = cv2.resize(bgr_native, (content_w, content_h),
                                     interpolation=cv2.INTER_LANCZOS4)
                if pad_x or pad_y:
                    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
                    canvas[pad_y:pad_y + content_h, pad_x:pad_x + content_w] = resized
                    bgr_canvas = canvas
                else:
                    bgr_canvas = resized
                if alpha_native is not None:
                    small = cv2.resize(alpha_native, (content_w, content_h),
                                       interpolation=cv2.INTER_LINEAR)
                    if pad_x or pad_y:
                        alpha_canvas = np.zeros((height, width), dtype=alpha_native.dtype)
                        alpha_canvas[pad_y:pad_y + content_h, pad_x:pad_x + content_w] = small
                    else:
                        alpha_canvas = small
                else:
                    alpha_canvas = None
            target = dataset / str(frame) / image.name
            if not cv2.imwrite(str(target), bgr_canvas, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f'Could not write {target}')

            if args.visibility_resolution == 'native':
                # CoTracker runs on the untouched source resolution, so the
                # foreground mask keeps its full detail and the query points
                # land on real pixels instead of on an upscaled canvas.  The
                # tracks come back in source pixel coordinates, so they are
                # mapped into the prepared canvas before they are folded into
                # the 81x144 visibility grid.
                proc_bgr, proc_alpha = bgr_native, alpha_native
            else:
                proc_bgr, proc_alpha = bgr_canvas, alpha_canvas
                map_sx, map_sy = 1.0, 1.0
                map_ox, map_oy = 0.0, 0.0

            current = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
            if previous is not None:
                pair = torch.from_numpy(np.stack([current, previous])).permute(0,3,1,2)[None].float().cuda()
                foreground = foreground_mask(current, proc_alpha).astype(np.float32)
                mask = torch.from_numpy(foreground)[None, None].cuda()
                if foreground.any():
                    with torch.inference_mode():
                        tracks, visible = model(pair, grid_size=81, grid_query_frame=0,
                                                backward_tracking=False, segm_mask=mask)
                    track_px = tracks.cpu().numpy()
                    if map_sx != 1.0 or map_sy != 1.0 or map_ox or map_oy:
                        track_px = track_px.copy()
                        track_px[..., 0] = track_px[..., 0] * map_sx + map_ox
                        track_px[..., 1] = track_px[..., 1] * map_sy + map_oy
                    masks[frame - 1] = _mask_from_pair(
                        track_px, visible.cpu().numpy(),
                        mask_height=81, mask_width=144,
                        scale_x=width/144, scale_y=height/81)
                else:
                    masks[frame - 1].fill(255)
                del pair, mask
            previous = current
            if frame % 25 == 0 or frame == end - 1:
                print(f'camera={camera_id} frame={frame}/{end-1}', flush=True)
        temporary = visibility_root / f'{camera_id}.tmp.npy'
        np.save(temporary, masks)
        temporary.replace(completed)
    flow = np.full((end - 1, max(metadata['camera_ids']) + 1, 81, 144), 255, dtype=np.uint8)
    for camera_id in metadata['camera_ids']:
        flow[:, camera_id] = np.load(visibility_root / f'{camera_id}.npy')
    temporary = args.output / 'visibility.tmp.npz'
    np.savez_compressed(temporary, flow)
    temporary.replace(args.output / 'visibility.npz')
    print(f'Inputs complete: {dataset}; visibility={flow.shape}', flush=True)


if __name__ == '__main__':
    main()
