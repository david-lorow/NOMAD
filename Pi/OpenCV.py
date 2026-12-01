#!/usr/bin/env python3
"""Calibrate a camera using a flat checkerboard (OpenCV pinhole model).

Examples:
  python3 OpenCV.py --camera 0 --width 640 --height 480
  python3 OpenCV.py --picamera --width 640 --height 480 --lens-position 1.0
  python3 OpenCV.py --images 'calibration_images/*.png'

Default board: 9 x 6 INNER corners (10 x 7 squares), 25 mm squares.
Use the actual measured square size and the resolution/focus of your application.
"""

import argparse
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--camera', type=int, default=0, help='OpenCV camera device index (default: 0)')
    source.add_argument('--picamera', action='store_true', help='Use Picamera2 for Raspberry Pi CSI cameras')
    source.add_argument('--images', help='Glob for existing calibration images; no GUI required')
    p.add_argument('--cols', type=int, default=9, help='Number of inner corners across board')
    p.add_argument('--rows', type=int, default=6, help='Number of inner corners down board')
    p.add_argument('--square-mm', type=float, default=25.0, help='Measured side length of one square in mm')
    p.add_argument('--width', type=int, default=640, help='Requested capture width')
    p.add_argument('--height', type=int, default=480, help='Requested capture height')
    p.add_argument('--samples', type=int, default=20, help='Number of accepted views before calibration')
    p.add_argument('--lens-position', type=float, help='Picamera2 manual focus in diopters (0 = infinity); match your application')
    p.add_argument('--save-views', type=Path, help='Optional directory for accepted raw calibration images')
    p.add_argument('--output', type=Path, default=Path('camera_intrinsics.json'))
    a = p.parse_args()
    if min(a.cols, a.rows) < 3 or a.square_mm <= 0 or a.samples < 10 or min(a.width, a.height) < 1:
        p.error('Use at least 3x3 inner corners, a positive square size and resolution, and at least 10 samples.')
    if a.lens_position is not None and not a.picamera:
        p.error('--lens-position requires --picamera')
    return a


def find_corners(frame, board, offline=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # The sector-based detector is useful for saved images but can be slow live.
    if offline and hasattr(cv2, 'findChessboardCornersSB'):
        ok, corners = cv2.findChessboardCornersSB(gray, board)
        if ok:
            return corners.astype(np.float32)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    if not offline:
        flags |= cv2.CALIB_CB_FAST_CHECK
    ok, corners = cv2.findChessboardCorners(gray, board, flags)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def from_images(a, board):
    points, size = [], None
    for name in sorted(glob.glob(a.images)):
        frame = cv2.imread(name)
        if frame is None:
            print(f'Skipped unreadable image: {name}')
            continue
        current_size = (frame.shape[1], frame.shape[0])
        corners = find_corners(frame, board, offline=True)
        if corners is None:
            print(f'No full checkerboard: {name}')
            continue
        if size is not None and current_size != size:
            raise RuntimeError('All accepted images must have the same resolution.')
        size = current_size
        points.append(corners)
        print(f'Accepted {len(points)}: {name}')
    return points, size


def from_camera(a, board):
    points, size = [], None
    cap, pi = None, None
    if a.save_views:
        a.save_views.mkdir(parents=True, exist_ok=True)
    try:
        if a.picamera:
            from picamera2 import Picamera2
            pi = Picamera2()
            config = pi.create_video_configuration(main={'size': (a.width, a.height), 'format': 'RGB888'})
            pi.configure(config)
            if a.lens_position is not None:
                from libcamera import controls
                pi.set_controls({'AfMode': controls.AfModeEnum.Manual, 'LensPosition': a.lens_position})
            pi.start()
        else:
            cap = cv2.VideoCapture(a.camera)
            if not cap.isOpened():
                raise RuntimeError(f'Could not open camera {a.camera}. For Pi CSI cameras, try --picamera.')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        print('SPACE: capture a detected board | Q/ESC: finish (minimum 10 views)')
        print('Move and tilt the board across the entire image; avoid identical poses.')
        print('Keep the camera focus, zoom, crop, and resolution fixed.')
        while len(points) < a.samples:
            if pi is not None:
                # Picamera2 RGB888 arrays are in BGR byte order for OpenCV.
                frame = pi.capture_array('main')
            else:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera frame capture failed.')
            current_size = (frame.shape[1], frame.shape[0])
            if size is None:
                size = current_size
                print(f'Actual capture resolution: {size[0]} x {size[1]}')
            elif current_size != size:
                raise RuntimeError('Camera resolution changed during calibration.')
            corners = find_corners(frame, board)
            preview = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(preview, board, corners, True)
            status = 'Board detected - SPACE' if corners is not None else 'Show full checkerboard'
            color = (0, 255, 0) if corners is not None else (0, 0, 255)
            cv2.putText(preview, f'{len(points)}/{a.samples} | {status}', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.imshow('Camera calibration', preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == 32 and corners is not None:
                # Reject almost identical image-space corner configurations.
                if any(np.sqrt(np.mean(np.sum((corners - old) ** 2, axis=2))) < 0.015 * math.hypot(*size) for old in points):
                    print('Too similar to an existing view; change board pose.')
                    continue
                points.append(corners.copy())
                if a.save_views:
                    path = a.save_views / f'view_{len(points):03d}.png'
                    if not cv2.imwrite(str(path), frame):
                        print(f'Warning: could not save {path}')
                print(f'Captured {len(points)}/{a.samples}')
    finally:
        if cap is not None:
            cap.release()
        if pi is not None:
            pi.close()
        cv2.destroyAllWindows()
    return points, size


def calibrate(a, board, points, size):
    if len(points) < 10 or size is None:
        raise RuntimeError(f'Only {len(points)} usable views; collect at least 10 (preferably 20-30).')
    # Planar 3-D board coordinates in millimeters, ordered like OpenCV corners.
    obj = np.zeros((board[0] * board[1], 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * a.square_mm
    objects = [obj.copy() for _ in points]
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objects, points, size, None, None)
    fx, fy, cx, cy = map(float, (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    w, h = size
    if not np.isfinite(K).all() or not np.isfinite(dist).all() or not np.isfinite(rms) or min(fx, fy) <= 0:
        raise RuntimeError('Invalid calibration. Capture more diverse, sharp views.')
    errors = []
    for corners, rvec, tvec in zip(points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((corners - projected) ** 2, axis=2)))))
    # Ideal undistorted pinhole FOV, allowing an off-center principal point.
    fov_x = math.degrees(math.atan(cx / fx) + math.atan((w - cx) / fx))
    fov_y = math.degrees(math.atan(cy / fy) + math.atan((h - cy) / fy))
    coeffs = dist.ravel().tolist()
    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, size, 0, size)
    return {
        'model': 'opencv_pinhole_5_coefficients',
        'image_width': w, 'image_height': h,
        'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
        'skew': float(K[0, 1]),
        'camera_matrix': K.tolist(),
        'distortion_coefficients': coeffs,
        'distortion_named': dict(zip(('k1', 'k2', 'p1', 'p2', 'k3'), coeffs)),
        'horizontal_fov_deg': fov_x, 'vertical_fov_deg': fov_y,
        'undistorted_camera_matrix_alpha0': new_K.tolist(),
        'undistorted_roi_xywh': [int(v) for v in roi],
        'rms_reprojection_error_px': float(rms),
        'per_view_rms_error_px': errors,
        'num_views': len(points),
        'checkerboard_inner_corners': list(board),
        'checkerboard_square_mm': a.square_mm,
        'lens_position_requested_diopters': a.lens_position,
    }


def main():
    a = arguments()
    board = (a.cols, a.rows)
    try:
        points, size = from_images(a, board) if a.images else from_camera(a, board)
        result = calibrate(a, board, points, size)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    except (RuntimeError, OSError, ImportError, cv2.error) as exc:
        raise SystemExit(f'Calibration failed: {exc}') from None
    print('\nCamera matrix K:')
    print(np.array(result['camera_matrix']))
    print('\nIntrinsics (pixels):')
    for name in ('fx', 'fy', 'cx', 'cy', 'skew'):
        print(f'  {name:5s} = {result[name]:.6f}')
    print('\nDistortion:', result['distortion_named'])
    print(f"Ideal pinhole FOV: {result['horizontal_fov_deg']:.2f} x {result['vertical_fov_deg']:.2f} degrees")
    rms = result['rms_reprojection_error_px']
    print(f'RMS reprojection error: {rms:.4f} px ({len(points)} views)')
    if rms > 1.0:
        print('Warning: RMS above 1 pixel. Check blur, board flatness and pose diversity; recalibrate if needed.')
    print(f'Saved: {a.output.resolve()}')


if __name__ == '__main__':
    main()
