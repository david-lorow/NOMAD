"""Measure a clicked DINOv3 target with a parallel C++ geometry worker.

An optional JSON config contains image_width, image_height, fx, fy, cx, cy
and target_width (meters). Optional vehicle keys are wheelbase and
camera_forward (required together), camera_right, yaw, pitch, and roll.
Translations are in meters. Angles are in degrees, right-positive yaw,
down-positive pitch, and clockwise roll as seen in the image. Optional
distortion is an array of OpenCV lens distortion coefficients.
Set camera_backend to "picamera2" for a CSI camera. Optional sensor_mode is
[sensor width, sensor height, bit depth]. Optional lens_position sets fixed
focus in dioptres. Picamera2 uses continuous autofocus when it is supported
and lens_position is omitted. Optional camera_device selects a V4L2 device path.
Optional zoom (1 to 4) crops the center before DINO, so smaller or farther
targets cover more patches, at the cost of a narrower view.
"""

import argparse
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import json
from math import hypot, isfinite
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import cv2
import numpy as np

import dino_only_depth as dino


WINDOW = "NOMAD | DINO Geometry"
GEOMETRY_HEIGHT = 94
PREVIEW_SIZE = (dino.PREVIEW_SIZE[0], dino.PREVIEW_SIZE[1] + GEOMETRY_HEIGHT)
RECORDING = "dino_math_recording.avi"
SCREENSHOT = "dino_math.jpg"
AI_THREADS = 3
# The C++ worker accepts square feature grids up to 256 x 256 patches.
MAX_MODEL_SIZE = 256 * dino.PATCH_SIZE


@dataclass(frozen=True)
class Configuration:
    image_width: int | None = None
    image_height: int | None = None
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    target_width: float | None = None
    wheelbase: float | None = None
    camera_forward: float | None = None
    camera_right: float = 0
    yaw: float = 0
    pitch: float = 0
    roll: float = 0
    distortion: tuple[float, ...] = ()
    camera_backend: str = "v4l2"
    sensor_mode: tuple[int, int, int] | None = None
    lens_position: float | None = None
    camera_device: str | None = None
    zoom: float = 1

    def __post_init__(self):
        if type(self.zoom) not in (int, float) or not 1 <= self.zoom <= 4:
            raise ValueError("zoom must be a number from 1 to 4")
        size = (self.image_width, self.image_height)
        if any(n is not None for n in size) and any(type(n) is not int or n <= 0 for n in size):
            raise ValueError("Supply image_width and image_height together as positive integers")
        if self.camera_backend not in ("v4l2", "picamera2"):
            raise ValueError("camera_backend must be v4l2 or picamera2")
        if self.camera_device is not None and (
                self.camera_backend != "v4l2" or not isinstance(self.camera_device, str)
                or not self.camera_device.strip()):
            raise ValueError("camera_device requires a V4L2 device path")
        if self.sensor_mode is not None and (
                self.camera_backend != "picamera2" or not isinstance(self.sensor_mode, (list, tuple))
                or len(self.sensor_mode) != 3 or any(type(n) is not int or n <= 0 for n in self.sensor_mode)):
            raise ValueError("sensor_mode requires Picamera2 and [sensor width, sensor height, bit depth]")
        if self.lens_position is not None and (
                self.camera_backend != "picamera2" or type(self.lens_position) not in (int, float)
                or not isfinite(self.lens_position) or self.lens_position < 0):
            raise ValueError("lens_position requires Picamera2 and a nonnegative, finite position in dioptres")
        intrinsics = (self.fx, self.fy, self.cx, self.cy)
        if any(value is not None for value in intrinsics) and None in intrinsics:
            raise ValueError("Supply fx, fy, cx and cy together")
        if self.fx is not None and self.image_width is None:
            raise ValueError("Supply the full image_width and image_height used to calibrate the camera")
        if None in (self.camera_right, self.yaw, self.pitch, self.roll):
            raise ValueError("Omit unmeasured mount angles and offsets to use the centered, level mount")
        if any(value is not None and (type(value) not in (float, int) or not isfinite(value))
               for value in (*intrinsics, self.target_width, self.wheelbase, self.camera_forward,
                             self.camera_right, self.yaw, self.pitch, self.roll)):
            raise ValueError("Calibration values must be finite numbers")
        if any(value is not None and value <= 0 for value in (self.fx, self.fy, self.target_width, self.wheelbase)):
            raise ValueError("Focal lengths, target width and wheelbase must be positive")
        if (self.wheelbase is None) != (self.camera_forward is None):
            raise ValueError("Supply wheelbase and camera_forward together")
        if not isinstance(self.distortion, (list, tuple)) or (self.distortion and (
                self.fx is None or len(self.distortion) not in (4, 5, 8, 12, 14)
                or not all(type(x) in (int, float) and isfinite(x) for x in self.distortion))):
            raise ValueError("distortion requires intrinsics and 4, 5, 8, 12 or 14 finite coefficients")

    @property
    def capture_size(self):
        return (640, 480) if self.image_width is None else (self.image_width, self.image_height)

    def crop_box(self, width, height):
        """Return left, top and side of the centered square that DINO sees."""
        square = min(width, height)
        side = round(square / self.zoom)
        inset = (square - side) // 2
        return (width - square) // 2 + inset, (height - square) // 2 + inset, side

    def worker_settings(self, threshold):
        # Cropping moves the principal point. Focal lengths stay in camera pixels.
        left, top, _ = self.crop_box(*self.capture_size)
        return(self.fx or 0, self.fy or 0,
                0 if self.cx is None else self.cx - left, 0 if self.cy is None else self.cy - top,
                self.target_width or 0, self.wheelbase or 0, self.camera_forward or 0,
                self.camera_right, self.yaw, self.pitch, self.roll, threshold)

    def rectification(self):
        if not self.distortion:
            return None
        matrix = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)
        distortion = np.array(self.distortion, dtype=np.float64)
        return cv2.initUndistortRectifyMap(matrix, distortion, None, matrix, self.capture_size, cv2.CV_16SC2)


@dataclass(frozen=True)
class Measurement:
    area: int
    clipped: bool
    u: float
    v: float
    width: float
    left: float
    right: float
    z: float
    x: float
    y: float
    bearing: float
    elevation: float
    rear_forward: float
    front_forward: float
    axle_right: float
    axle_bearing: float
    camera_range: float
    rear_range: float
    steering: float
    elapsed_ms: float
    mask: np.ndarray | None


@dataclass
class Selection:
    target: dino.Target
    center: tuple[float, float]


@dataclass(frozen=True)
class GeometryRequest:
    preview: dino.Preview
    selection: Selection
    similarity: np.ndarray
    result: Future


def exchange_measurement(process, scores, image_shape, center):
    grid_height, grid_width = scores.shape
    height, width = image_shape
    x, y = center
    radius = dino.MATCH_RADIUS * hypot(width / grid_width, height / grid_height)
    header = f"{grid_width} {grid_height} {width} {height} {x:.9g} {y:.9g} {radius:.9g}\n"
    values = " ".join(f"{score:.9g}" for score in scores.flat)
    try:
        process.stdin.write((header + values + "\n").encode("ascii"))
        process.stdin.flush()
        fields = process.stdout.readline().split()
        if len(fields) != 20:
            raise RuntimeError("The C++ geometry worker returned an incomplete measurement")
        area, clipped = int(fields[0]), bool(int(fields[1]))
        mask = None
        if area:
            data = process.stdout.read(width * height)
            if len(data) != width * height:
                raise RuntimeError("The C++ geometry worker returned an incomplete mask")
            mask = np.frombuffer(data, dtype=np.uint8).reshape(height, width)
        return Measurement(area, clipped, *map(float, fields[2:]), mask)
    except (BrokenPipeError, ValueError) as error:
        raise RuntimeError("Could not read a measurement from the C++ geometry worker") from error


@contextmanager
def geometry_worker(config, threshold):
    compiler = shutil.which("c++")
    if compiler is None:
        raise RuntimeError("The geometry worker needs a C++17 compiler available as c++")

    with TemporaryDirectory(prefix="nomad-dino-math-") as directory:
        executable = Path(directory) / "dino_math_worker"
        source = Path(__file__).with_name("dino_math_worker.cpp")
        try:
            subprocess.run([compiler, "-std=c++17", "-O3", str(source), "-o", str(executable)], check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Could not compile {source.name}") from error

        with subprocess.Popen([str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process, \
                ThreadPoolExecutor(max_workers=1) as pipe_io:
            try:
                settings = " ".join(str(value) for value in config.worker_settings(threshold))
                process.stdin.write((settings + "\n").encode("ascii"))
                process.stdin.flush()

                def submit(scores, shape, center):
                    return pipe_io.submit(exchange_measurement, process, scores, shape, center)

                yield submit
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@contextmanager
def processing_cores():
    available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    if available:
        io_core = available[0]
        ai_cores = tuple(available[1:AI_THREADS + 1]) or (io_core,)
        threads = len(ai_cores)
        print(f"Camera, preview and C++ CPU {io_core} | DINO CPUs {', '.join(map(str, ai_cores))}", flush=True)
    else:
        ai_cores = ()
        threads = min(AI_THREADS, max(1, (os.cpu_count() or 1) - 1))
        print(f"DINO CPU threads {threads} | OS-managed core placement", flush=True)

    previous_cv_threads = cv2.getNumThreads()
    if available:
        # The C++ process and camera thread inherit this affinity when started.
        os.sched_setaffinity(0, {io_core})
    try:
        cv2.setNumThreads(1)
        yield ai_cores, threads
    finally:
        if available:
            os.sched_setaffinity(0, available)
        cv2.setNumThreads(previous_cv_threads)


def initialize_inference(cores, threads, model_size=dino.MODEL_SIZE):
    if cores:
        os.sched_setaffinity(0, cores)
    dino.initialize_worker(threads, model_size)


@contextmanager
def camera_reader(config):
    if config.camera_backend == "v4l2":
        device = dino.CAMERA if config.camera_device is None else config.camera_device
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                device_path = config.camera_device or f"/dev/video{dino.CAMERA}"
                raise RuntimeError(f"Could not open camera {device_path}")
            width, height = config.capture_size
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            yield cap.read
        finally:
            cap.release()
        return

    try:
        from libcamera import controls
        from picamera2 import Picamera2
    except ImportError as error:
        raise RuntimeError(
            "Picamera2 is unavailable. Install python3-picamera2 and expose system site-packages to this environment."
        ) from error

    camera = Picamera2(dino.CAMERA)
    try:
        sensor = {}
        if config.sensor_mode is not None:
            width, height, bit_depth = config.sensor_mode
            sensor = {"output_size": (width, height), "bit_depth": bit_depth}
        focus = {}
        if config.lens_position is not None:
            focus = {"AfMode": controls.AfModeEnum.Manual, "LensPosition": config.lens_position}
        elif "AfMode" in camera.camera_controls:
            focus = {"AfMode": controls.AfModeEnum.Continuous}

        # Picamera2 RGB888 arrays use the BGR byte order expected by OpenCV.
        settings = camera.create_video_configuration(
            main={"size": config.capture_size, "format": "RGB888"},
            sensor=sensor, raw=None, controls=focus, queue=False,
        )
        camera.configure(settings)
        if config.sensor_mode is not None:
            active = camera.camera_configuration()["sensor"]
            if (*active["output_size"], active["bit_depth"]) != tuple(config.sensor_mode):
                raise RuntimeError(f"Picamera2 selected sensor mode {active}, expected {config.sensor_mode}")
        camera.start()
        yield lambda: (True, camera.capture_array("main"))
    finally:
        camera.close()


def capture_frames(read_frame, config, frames, stop):
    while not stop.is_set():
        ok, frame = read_frame()
        if not ok or frame is None:
            if config.camera_backend == "v4l2":
                device_path = config.camera_device or f"/dev/video{dino.CAMERA}"
                raise RuntimeError(f"Camera read failed on {device_path}")
            raise RuntimeError("Camera read failed")
        width, height = frame.shape[:2][::-1]
        if (config.fx is not None or config.camera_backend == "picamera2") and (width, height) != config.capture_size:
            raise RuntimeError(
                f"Camera returned {width}x{height}. Calibrate at the capture resolution or set a supported mode."
            )
        frames.append((frame, perf_counter()))


@contextmanager
def latest_camera_frames(read_frame, config):
    frames = deque(maxlen=1)
    stop = Event()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera") as camera_io:
        capture = camera_io.submit(capture_frames, read_frame, config, frames, stop)

        def latest():
            if capture.done():
                capture.result()
            return frames[-1] if frames else None

        try:
            yield latest
        finally:
            stop.set()


def submit_frame(reading, dino_worker, remap, config):
    frame, captured_at = reading
    if remap is not None:
        frame = cv2.remap(frame, *remap, interpolation=cv2.INTER_LINEAR)
    left, top, side = config.crop_box(*frame.shape[:2][::-1])
    view = np.ascontiguousarray(frame[top:top + side, left:left + side])
    return dino.PendingFrame(view, captured_at, dino_worker.submit(dino.predict_in_worker, view))


def select(preview, x, y):
    width, height = preview.image.shape[:2][::-1]
    cx = float(np.clip((x + 0.5) * width / dino.DISPLAY_SIZE - 0.5, 0, width - 1))
    cy = float(np.clip((y + 0.5) * height / dino.DISPLAY_SIZE - 0.5, 0, height - 1))
    return Selection(dino.select_target(preview.features, x, y), (cx, cy))


def draw_width(panels, measurement):
    width, height = measurement.mask.shape[::-1]
    row = int(measurement.v + 0.5)
    y = int((row + 0.5) * dino.DISPLAY_SIZE / height)
    left = int((measurement.left + 0.5) * dino.DISPLAY_SIZE / width)
    right = int((measurement.right + 0.5) * dino.DISPLAY_SIZE / width)
    for panel in panels:
        cv2.line(panel, (left, y), (right, y), dino.STATUS_ACCENT, 1, cv2.LINE_AA)
        for x in (left, right):
            cv2.line(panel, (x, y - 4), (x, y + 4), dino.STATUS_ACCENT, 1, cv2.LINE_AA)


def geometry_footer(image, config, measurement):
    image = cv2.copyMakeBorder(image, 0, GEOMETRY_HEIGHT, 0, 0, cv2.BORDER_CONSTANT, value=dino.STATUS_BACKGROUND)
    top = dino.PREVIEW_SIZE[1]
    cv2.line(image, (0, top), (PREVIEW_SIZE[0] - 1, top), dino.STATUS_BORDER, 1)
    cv2.line(image, (dino.DISPLAY_SIZE, top), (dino.DISPLAY_SIZE, PREVIEW_SIZE[1] - 1), dino.STATUS_BORDER, 1)
    x, y = dino.CAMERA_TEXT_X, top + 22
    if measurement is None or not measurement.area:
        dino.draw_text(image, "Select a target to measure its width", (x, y), dino.STATUS_MUTED)
    elif isfinite(measurement.width):
        dino.draw_text(image, f"Width {measurement.width:.1f} px | Area {measurement.area:,} px", (x, y))
    else:
        label = "Width unavailable (clipped)" if measurement.clipped else "Width unavailable at center row"
        dino.draw_text(image, label, (x, y), dino.STATUS_MUTED)

    x = dino.DINO_TEXT_X
    if config.fx is None:
        dino.draw_text(image, "Set camera intrinsics for angles and depth", (x, y), dino.STATUS_MUTED)
    elif measurement is not None and measurement.area:
        dino.draw_text(image, f"Bearing {measurement.bearing:+.1f} deg | Elevation {measurement.elevation:+.1f} deg",
                       (x, y))
        if isfinite(measurement.z):
            dino.draw_text(image, f"Z {measurement.z:.2f} m | X {measurement.x:+.2f} m | Y {measurement.y:+.2f} m",
                           (x, y + 21), dino.STATUS_ACCENT)
            if isfinite(measurement.rear_forward):
                dino.draw_text(image, f"Rear {measurement.rear_forward:.2f} m | Front {measurement.front_forward:.2f} m"
                               " forward", (x, y + 42), dino.STATUS_MUTED)
                dino.draw_text(image, f"Rear bearing {measurement.axle_bearing:+.1f} deg | Right {measurement.axle_right:+.2f} m",
                               (x, y + 63), dino.STATUS_MUTED)
        elif config.target_width is None:
            dino.draw_text(image, "Set the target's measured width for depth", (x, y + 21), dino.STATUS_MUTED)
        else:
            dino.draw_text(image, "Depth unavailable for this mask", (x, y + 21), dino.STATUS_MUTED)

    if measurement is not None:
        x = dino.CAMERA_TEXT_X
        dino.draw_text(image, f"C++ geometry {measurement.elapsed_ms:.1f} ms", (x, y + 21), dino.STATUS_MUTED)
        if isfinite(measurement.camera_range):
            ranges = f"Camera range {measurement.camera_range:.2f} m"
            if isfinite(measurement.rear_range):
                ranges += f" | Rear range {measurement.rear_range:.2f} m"
            dino.draw_text(image, ranges, (x, y + 42), dino.STATUS_MUTED)
        if isfinite(measurement.steering):
            dino.draw_text(image, f"Steering {measurement.steering:+.1f} deg", (x, y + 63), dino.STATUS_ACCENT)
    return image


def tracking_panels(preview, measurement, scores, colormap=cv2.COLORMAP_BONE):
    size = (dino.DISPLAY_SIZE, dino.DISPLAY_SIZE)
    camera = cv2.resize(preview.image, size)
    similarity = np.zeros_like(camera)
    if scores is not None:
        pixels = cv2.resize(scores, size, interpolation=cv2.INTER_LINEAR)
        low, high = np.percentile(scores, [5, 99])
        strength = np.clip((pixels - low) / (high - low + 1e-8), 0, 1)
        heatmap = cv2.applyColorMap((255 * strength).astype(np.uint8), colormap)
        cv2.addWeighted(camera, 0.2, heatmap, 0.8, 0, dst=similarity)
    panels = camera, similarity
    if measurement is not None and measurement.mask is not None:
        dino.draw_match(panels, measurement.mask, (measurement.u, measurement.v))
        if isfinite(measurement.width):
            draw_width(panels, measurement)
    return panels


def render(preview, selection, config, *, measurement=None, scores=None):
    panels = tracking_panels(preview, measurement, scores)
    camera_label, match_label = "Click a target to select it", "No target selected"
    footprint_label, motion_label, changes = "", "", None
    target = selection.target if selection is not None else None

    if target is not None:
        camera_label, match_label = "Click a new target to switch", "Measuring target..."
        if measurement is not None and measurement.mask is None:
            target.clear_readings()
            match_label = "Target lost"
        elif measurement is not None:
            x, y = measurement.u, measurement.v
            grid_height, grid_width = scores.shape
            height, width = measurement.mask.shape
            direction = target.update_motion((measurement.area, x, y), (width / grid_width, height / grid_height),
                                             preview.captured_at)
            match_label = f"Center ({x:.0f}, {y:.0f})"
            if target.reference_area is not None:
                footprint_label = f"Avg area {target.reference_area:,.0f} px"
            if direction is not None:
                motion_label = f"Moving {direction}"
            elif target.reference_area is None:
                motion_label = "Establishing baseline"
            else:
                changes = tuple(target.area_changes)

    image = dino.make_status_preview(camera_label, match_label, footprint_label=footprint_label,
                                     last_direction=target.last_direction if target is not None else None,
                                     dino_ms=preview.dino_ms)
    image[:dino.DISPLAY_SIZE] = np.hstack(panels)
    if motion_label:
        dino.draw_text(image, motion_label, (dino.DINO_TEXT_X, dino.DISPLAY_SIZE + 103), dino.STATUS_ACCENT)
    return geometry_footer(image, config, measurement), changes


class GeometryView:
    window = WINDOW
    size = PREVIEW_SIZE
    recording = RECORDING
    screenshot = SCREENSHOT
    render = staticmethod(render)
    stamp = staticmethod(dino.stamp_status)
    session = staticmethod(nullcontext)

    def loading(self, config):
        image = dino.make_status_preview("Waiting for the first frame...", "Loading DINOv3...")
        return geometry_footer(image, config, None)

    def on_key(self, key):
        return False

    def on_selection(self, selected):
        pass

    def on_measurement(self, measurement, captured_at):
        pass

    def on_exit(self):
        pass


def show_feed(writer, config, get_latest_frame, submit_geometry, inference_settings, view,
              model_size=dino.MODEL_SIZE):
    clicked = None

    def on_click(event, x, y, _flags, _param):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < dino.DISPLAY_SIZE and 0 <= y < dino.DISPLAY_SIZE:
            clicked = (x, y)

    cv2.setMouseCallback(view.window, on_click)
    cv2.imshow(view.window, view.loading(config))
    remap = config.rectification()
    last_reading = None
    selection = request = pending_frame = latest = displayed = selection_frame = submitted = None
    image = changes = next_refresh = None
    interval = 1 / dino.RECORDING_FPS

    with ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=initialize_inference,
                             initargs=(*inference_settings, model_size)) as inference, ExitStack() as cleanup:
        cleanup.callback(view.on_exit)
        started = inference.submit(os.getpid)
        while True:
            key = cv2.waitKey(10) & 0xFF
            if ord("A") <= key <= ord("Z"):
                key += ord("a") - ord("A")
            if view.on_key(key):
                clicked = None
            if key == ord("q"):
                return
            if key == ord("s") and displayed is not None:
                snapshot = view.stamp(image, displayed.captured_at, perf_counter(), changes)
                if not cv2.imwrite(view.screenshot, snapshot):
                    raise RuntimeError(f"Could not save {view.screenshot}")

            update = None
            reset = key == ord("r")
            if reset:
                selection = selection_frame = submitted = clicked = None
                view.on_selection(False)
            if clicked is not None:
                if displayed is not None:
                    selection = select(displayed, *clicked)
                    selection_frame, submitted = displayed, None
                    update = (displayed, None, None)
                    view.on_selection(True)
                clicked = None

            if pending_frame is not None and pending_frame.done():
                latest = pending_frame.result()
                pending_frame = None
            reading = get_latest_frame()
            if pending_frame is None and started.done():
                started.result()
                if reading is not None and reading is not last_reading:
                    pending_frame = submit_frame(reading, inference, remap, config)
                    last_reading = reading

            if request is not None and request.result.done():
                result = request.result.result()
                if request.selection is selection:
                    view.on_measurement(result, request.preview.captured_at)
                    update = (request.preview, result, request.similarity)
                    if result.area:
                        selection.center = (result.u, result.v)
                request = None
            if selection is None and latest is not None and (latest is not displayed or reset):
                update = (latest, None, None)
            if selection is not None and request is None:
                candidate = selection_frame if selection_frame is not None else latest
                if candidate is not None and candidate is not submitted:
                    similarity = candidate.features @ selection.target.feature
                    scores = np.where(np.isfinite(similarity), similarity, -1.0)
                    result = submit_geometry(scores, candidate.image.shape[:2], selection.center)
                    request = GeometryRequest(candidate, selection, scores, result)
                    submitted, selection_frame = candidate, None

            now = perf_counter()
            refresh = False
            while next_refresh is not None and next_refresh <= now:
                if writer is not None:
                    writer.write(view.stamp(image, displayed.captured_at, next_refresh, changes))
                next_refresh += interval
                refresh = True
            if update is not None:
                displayed, result, scores = update
                image, changes = view.render(displayed, selection, config, measurement=result, scores=scores)
                if next_refresh is None:
                    if writer is not None:
                        writer.write(view.stamp(image, displayed.captured_at, now, changes))
                    next_refresh = now + interval
            if update is not None or refresh:
                cv2.imshow(view.window, view.stamp(image, displayed.captured_at, perf_counter(), changes))


def run(*, config=None, record=False, threshold=dino.MIN_SIMILARITY, view=None, model_size=dino.MODEL_SIZE):
    dino.validate_model_size(model_size)
    if model_size > MAX_MODEL_SIZE:
        raise ValueError(f"The geometry worker supports DINO input up to {MAX_MODEL_SIZE}x{MAX_MODEL_SIZE}")
    if not isfinite(threshold) or not -1 < threshold < 1:
        raise ValueError("threshold must be between -1 and 1")
    config = config if config is not None else Configuration()
    view = view if view is not None else GeometryView()
    with (processing_cores() as inference_settings, view.session(),
          geometry_worker(config, threshold) as submit_geometry, camera_reader(config) as read_frame):
        writer, window_open = None, False
        try:
            if record:
                writer = cv2.VideoWriter(view.recording, cv2.VideoWriter_fourcc(*"MJPG"), dino.RECORDING_FPS, view.size)
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open {view.recording}")
            cv2.namedWindow(view.window, cv2.WINDOW_AUTOSIZE)
            window_open = True
            with latest_camera_frames(read_frame, config) as get_latest_frame:
                show_feed(writer, config, get_latest_frame, submit_geometry, inference_settings, view, model_size)
        finally:
            if writer is not None:
                writer.release()
            if window_open:
                cv2.destroyWindow(view.window)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="JSON with measured camera, target and optional vehicle dimensions.")
    parser.add_argument("--record", action="store_true", help=f"Save the live preview to {RECORDING}.")
    parser.add_argument("--threshold", type=float, default=dino.MIN_SIMILARITY,
                        help="Cosine similarity threshold for the mask (default: %(default)s).")
    dino.add_model_size_argument(parser)
    args = parser.parse_args()
    try:
        config = Configuration(**json.loads(args.config.read_text())) if args.config else Configuration()
        if not -1 < args.threshold < 1:
            raise ValueError("threshold must be between -1 and 1")
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    try:
        run(config=config, record=args.record, threshold=args.threshold, model_size=args.model_size)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
