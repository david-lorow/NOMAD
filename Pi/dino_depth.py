"""Track a clicked DINOv3 region and display its estimated YOLO depth."""

import argparse
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from math import atan2, ceil, cos, degrees, hypot, isfinite, radians, sin, tan
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

CAMERA = 0
MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
MODEL_SIZE = 224
DEPTH_SIZE = 384
DISPLAY_SIZE = 400
RECORDING_FPS = 10.0
STATUS_HEIGHT = 156
PREVIEW_SIZE = (DISPLAY_SIZE * 3, DISPLAY_SIZE + STATUS_HEIGHT)
WINDOW = "NOMAD"
MODEL_THREADS = 2
MATCH_RADIUS = 4  # DINO patches around the last accepted match
MIN_SIMILARITY = 0.65  # Raw cosine similarity
SIMILARITY_MARGIN = 0.08  # Include nearby patches within this score of the peak
DEPTH_HISTORY = 3
MOTION_HISTORY = 3
CENTER_DEADBAND_M = 0.25
CENTER_DEADBAND_PATCHES = 0.75
AREA_HISTORY = 5
AREA_DEADBAND_PATCHES = 0.5
AREA_JITTER_PATCHES = 2
LAST_CHANGE_MIN_AGE_S = 1.0
TARGET_COLOR = (0, 255, 0)
STATUS_BACKGROUND = (54, 41, 23)  # #172936
STATUS_BORDER = (112, 99, 82)  # #526370
STATUS_FADED = (151, 137, 118)
STATUS_ACCENT = (95, 197, 244)  # #F4C55F
STATUS_TEXT = (255, 255, 255)
STATUS_MUTED = (228, 220, 208)  # #D0DCE4
CAMERA_TEXT_X, DINO_TEXT_X, DEPTH_TEXT_X = (16 + index * DISPLAY_SIZE for index in range(3))
SCREEN_DIRECTIONS = ("East", "Southeast", "South", "Southwest", "West", "Northwest", "North", "Northeast")
COMPASS_LABELS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")

_predict_frame = None


@dataclass
class Preview:
    image: np.ndarray
    features: np.ndarray
    depth: np.ndarray
    heatmap: np.ndarray
    dino_ms: float
    depth_ms: float
    captured_at: float
    elapsed_ms: float
    focal_length_px: float | None = None


@dataclass(frozen=True)
class PendingFrame:
    image: np.ndarray
    captured_at: float
    submitted_at: float
    dino: Future
    depth: Future
    focal_length_px: float | None = None

    def done(self):
        return self.dino.done() and self.depth.done()

    def result(self):
        features, dino_ms = self.dino.result()
        depth, heatmap, depth_ms = self.depth.result()
        elapsed_ms = (perf_counter() - self.submitted_at) * 1000
        return Preview(self.image, features, depth, heatmap, dino_ms, depth_ms, self.captured_at, elapsed_ms,
                       self.focal_length_px)


@dataclass
class Target:
    feature: np.ndarray
    point: tuple[int, int]
    depths: deque[float] = field(default_factory=lambda: deque(maxlen=DEPTH_HISTORY))
    centers: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=MOTION_HISTORY))
    standstill_areas: deque[int] = field(default_factory=lambda: deque(maxlen=AREA_HISTORY))
    reference_area: float | None = None
    reference_center: tuple[float, float] | None = None
    last_direction: str | None = None
    area_changes: deque[tuple[float, int]] = field(default_factory=deque)

    def clear_readings(self):
        self.depths.clear()
        self.centers.clear()
        self.standstill_areas.clear()
        self.reference_area = None
        self.reference_center = None
        self.last_direction = None
        self.area_changes.clear()

    def update_motion(self, footprint, patch_size, captured_at, *, center_deadband_px=None):
        area, x, y = footprint
        self.centers.append((x, y))
        if len(self.centers) < MOTION_HISTORY:
            return None

        x, y = np.median(self.centers, axis=0)
        if self.reference_center is None:
            self.reference_center = (x, y)

        if center_deadband_px is None:
            center_deadband_px = min(patch_size) * CENTER_DEADBAND_PATCHES
        reference_x, reference_y = self.reference_center
        dx, dy = x - reference_x, y - reference_y
        if hypot(dx, dy) > center_deadband_px:
            sector = int((degrees(atan2(dy, dx)) + 22.5) // 45) % len(SCREEN_DIRECTIONS)
            self.last_direction = SCREEN_DIRECTIONS[sector]
            self.reference_center = (x, y)
            self.standstill_areas.clear()
            return self.last_direction

        self.update_standstill_area(area, patch_size, captured_at)
        return None

    def update_standstill_area(self, area, patch_size, captured_at):
        self.standstill_areas.append(area)
        if len(self.standstill_areas) < AREA_HISTORY:
            return

        patch_width, patch_height = patch_size
        largest_patch_area = ceil(patch_width) * ceil(patch_height)
        if max(self.standstill_areas) - min(self.standstill_areas) > AREA_JITTER_PATCHES * largest_patch_area:
            return

        average = mean(self.standstill_areas)
        if self.reference_area is None:
            self.reference_area = average
            self.standstill_areas.clear()
            return

        # Compare settled averages. Keep the reference through small fluctuations.
        delta = self.reference_area - average
        if abs(delta) < patch_width * patch_height * AREA_DEADBAND_PATCHES:
            return

        self.reference_area = average
        self.standstill_areas.clear()
        self.area_changes.append((captured_at, round(delta)))
        cutoff = captured_at - LAST_CHANGE_MIN_AGE_S
        while len(self.area_changes) > 1 and self.area_changes[1][0] <= cutoff:
            self.area_changes.popleft()


def center_square(frame):
    width, height = frame.shape[:2][::-1]
    size = min(width, height)
    x = (width - size) // 2
    y = (height - size) // 2
    return frame[y:y + size, x:x + size]


def load_dino():
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    print("Loading DINOv3...", flush=True)
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    dino = AutoModel.from_pretrained(MODEL_NAME).eval()
    patch_size = dino.config.patch_size
    first_patch = 1 + dino.config.num_register_tokens

    def predict(view):
        start = perf_counter()
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        inputs = processor(
            images=rgb, size={"height": MODEL_SIZE, "width": MODEL_SIZE}, return_tensors="pt",
        )
        grid_height, grid_width = (length // patch_size for length in inputs.pixel_values.shape[-2:])
        with torch.inference_mode():
            tokens = dino(**inputs).last_hidden_state[0, first_patch:]
            features = F.normalize(tokens, dim=-1).reshape(grid_height, grid_width, -1).cpu().numpy()
        return features, (perf_counter() - start) * 1000

    return predict


def load_depth(weights):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.plotting import colorize_depth

    print(f"Loading YOLO depth from {weights}...", flush=True)
    depth_model = YOLO(str(weights))

    def limit_threads(_predictor):
        # Ultralytics can reset PyTorch's CPU thread count while setting up its predictor.
        if torch.get_num_threads() != MODEL_THREADS:
            torch.set_num_threads(MODEL_THREADS)

    depth_model.add_callback("on_predict_start", limit_threads)

    def predict(view):
        start = perf_counter()
        result = depth_model.predict(view, imgsz=DEPTH_SIZE, device="cpu", verbose=False)[0]
        if result.depth is None:
            raise RuntimeError("Expected depth output from yolo26n-depth.pt")
        depth = result.depth.data.cpu().numpy()
        if depth.shape != view.shape[:2]:
            raise RuntimeError(f"YOLO depth shape {depth.shape} does not match camera crop {view.shape[:2]}")
        depth_ms = (perf_counter() - start) * 1000
        depth_for_display = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
        heatmap = colorize_depth(depth_for_display, cmap="spectral")
        return depth, heatmap, depth_ms

    return predict


def model_core_pairs():
    if hasattr(os, "sched_getaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        if len(allowed) >= 2 * MODEL_THREADS:
            return tuple(allowed[:MODEL_THREADS]), tuple(allowed[MODEL_THREADS:2 * MODEL_THREADS])
    return (), ()


def initialize_worker(loader, cores, *args):
    global _predict_frame
    if cores:
        os.sched_setaffinity(0, cores)

    import torch

    torch.set_num_threads(MODEL_THREADS)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    _predict_frame = loader(*args)


def predict_in_worker(view):
    return _predict_frame(view)


def select_target(features, x, y):
    grid_width, grid_height = features.shape[:2][::-1]
    patch_x = x * grid_width // DISPLAY_SIZE
    patch_y = y * grid_height // DISPLAY_SIZE
    return Target(features[patch_y, patch_x].copy(), (patch_x, patch_y))


def find_match(similarity, point):
    grid_width, grid_height = similarity.shape[::-1]
    x, y = point
    x0 = max(0, x - MATCH_RADIUS)
    y0 = max(0, y - MATCH_RADIUS)
    x1 = min(grid_width, x + MATCH_RADIUS + 1)
    y1 = min(grid_height, y + MATCH_RADIUS + 1)
    search = similarity[y0:y1, x0:x1]
    peak_y, peak_x = np.unravel_index(np.argmax(search), search.shape)
    score = float(search[peak_y, peak_x])
    if score < MIN_SIMILARITY:
        return None

    # Keep only the connected group around the best patch in the search area.
    candidates = (search >= max(MIN_SIMILARITY, score - SIMILARITY_MARGIN)).astype(np.uint8)
    cv2.floodFill(candidates, None, (int(peak_x), int(peak_y)), 2, flags=4)
    mask = np.zeros(similarity.shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = candidates == 2
    return (x0 + int(peak_x), y0 + int(peak_y)), score, mask


def matched_footprint(mask):
    moments = cv2.moments(mask, binaryImage=True)
    area = int(moments["m00"])
    if not area:
        return None
    return area, moments["m10"] / area, moments["m01"] / area


def median_depth(depth, mask):
    valid = (mask != 0) & np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return None
    return float(np.median(depth[valid]))


def draw_text(image, label, point, color=STATUS_TEXT, scale=0.51, thickness=1):
    cv2.putText(image, label, point, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_shortcuts(image, y):
    x = CAMERA_TEXT_X
    scale = 0.48
    for label, color in (
        ("R", STATUS_ACCENT), ("eset  |  ", STATUS_MUTED),
        ("S", STATUS_ACCENT), ("creenshot  |  ", STATUS_MUTED),
        ("Q", STATUS_ACCENT), ("uit", STATUS_MUTED),
    ):
        draw_text(image, label, (x, y), color, scale)
        (width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x += width - 1


def draw_compass(image, last_direction):
    x, y = DISPLAY_SIZE * 2 - 50, DISPLAY_SIZE + 76
    cv2.circle(image, (x, y), 22, STATUS_BORDER, 1, cv2.LINE_AA)
    for index, (direction, label) in enumerate(zip(SCREEN_DIRECTIONS, COMPASS_LABELS)):
        angle = radians(index * 45)
        dx, dy = cos(angle), sin(angle)
        selected = direction == last_direction
        color = STATUS_ACCENT if selected else STATUS_FADED
        tail = (x + round(6 * dx), y + round(6 * dy))
        tip = (x + round(18 * dx), y + round(18 * dy))
        cv2.arrowedLine(image, tail, tip, color, 2 if selected else 1, cv2.LINE_AA, tipLength=0.42)
        scale = 0.34
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        point = (x + round(31 * dx) - width // 2, y + round(31 * dy) + height // 2)
        draw_text(image, label, point, color, scale)


def make_status_preview(camera_label, match_label="", depth_label="", rolling_label="", timings="", elapsed="", *,
                        footprint_label="", last_direction=None, center_filter=""):
    image = np.full((*PREVIEW_SIZE[::-1], 3), STATUS_BACKGROUND, dtype=np.uint8)
    y = DISPLAY_SIZE
    x_end = PREVIEW_SIZE[0] - 1
    for offset in (0, 39, 114):
        cv2.line(image, (0, y + offset), (x_end, y + offset), STATUS_BORDER, 1)
    for x in (DISPLAY_SIZE, 2 * DISPLAY_SIZE):
        cv2.line(image, (x, y), (x, y + 114), STATUS_BORDER, 1)

    for title, x in zip(("Camera", "DINOv3", "YOLO Depth"), (CAMERA_TEXT_X, DINO_TEXT_X, DEPTH_TEXT_X)):
        draw_text(image, title, (x, y + 27), scale=0.68, thickness=2)
    draw_text(image, center_filter, (DINO_TEXT_X + 116, y + 26), STATUS_MUTED, 0.45)

    draw_text(image, camera_label, (CAMERA_TEXT_X, y + 62))
    draw_shortcuts(image, y + 83)
    draw_text(image, f"{MODEL_THREADS} CPU threads per model", (CAMERA_TEXT_X, y + 103), STATUS_MUTED)
    draw_text(image, match_label, (DINO_TEXT_X, y + 62))
    draw_text(image, footprint_label, (DINO_TEXT_X, y + 83), STATUS_MUTED)
    draw_compass(image, last_direction)
    draw_text(image, depth_label, (DEPTH_TEXT_X, y + 62))
    draw_text(image, rolling_label, (DEPTH_TEXT_X, y + 83), STATUS_MUTED)
    draw_text(image, "NOMAD", (CAMERA_TEXT_X, y + 143), STATUS_ACCENT, 0.8, 2)
    draw_text(image, timings, (DINO_TEXT_X - 152, y + 141))
    draw_text(image, elapsed, (DEPTH_TEXT_X, y + 141), STATUS_ACCENT)
    return image


def draw_match(panels, pixel_mask, point):
    mask = cv2.resize(pixel_mask, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST_EXACT)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    width, height = pixel_mask.shape[::-1]
    x, y = point
    center = (int((x + 0.5) * DISPLAY_SIZE / width), int((y + 0.5) * DISPLAY_SIZE / height))
    for panel in panels:
        cv2.drawContours(panel, contours, -1, TARGET_COLOR, 2)
        cv2.circle(panel, center, 5, TARGET_COLOR, 2)


def render(preview, target):
    size = (DISPLAY_SIZE, DISPLAY_SIZE)
    camera = cv2.resize(preview.image, size)
    similarity_panel = np.zeros_like(camera)
    depth_panel = cv2.resize(preview.heatmap, size)
    panels = (camera, similarity_panel, depth_panel)
    camera_label = "Click a target to select it"
    match_label = "No target selected"
    footprint_label = ""
    depth_label = "Select a target for its median depth"
    rolling_label = ""
    depth_captured_at = None
    footprint = direction = None
    standstill_changes = None
    waiting_for_depth = False

    if target is not None:
        camera_label = "Click a new target to switch"
        similarity = preview.features @ target.feature
        similarity = np.where(np.isfinite(similarity), similarity, -1.0)
        low, high = np.percentile(similarity, [5, 99])
        display = np.clip((similarity - low) / (high - low + 1e-8), 0, 1)
        display = cv2.resize((display * 255).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
        heatmap = cv2.applyColorMap(display, cv2.COLORMAP_BONE)
        cv2.addWeighted(camera, 0.20, heatmap, 0.80, 0, dst=similarity_panel)

        match = find_match(similarity, target.point)
        if match is None:
            target.clear_readings()
            camera_label = "Click the target again to reselect it"
            match_label = "Target lost"
            depth_label = "No current target depth"
        else:
            target.point, score, patch_mask = match
            match_label = f"Cosine similarity {score:.2f}"
            width, height = preview.image.shape[:2][::-1]
            pixel_mask = cv2.resize(patch_mask, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
            footprint = matched_footprint(pixel_mask)
            distance = median_depth(preview.depth, pixel_mask)
            rolling_depth = None
            if distance is None:
                target.depths.clear()
                depth_label = "No valid depth in the matched region"
            else:
                target.depths.append(distance)
                rolling_depth = float(np.median(target.depths))
                depth_label = f"Frame median {distance:.2f} m"
                rolling_label = f"Rolling median {rolling_depth:.2f} m ({len(target.depths)}/{DEPTH_HISTORY})"
                depth_captured_at = preview.captured_at

            if footprint is None:
                target.clear_readings()
            else:
                _, x, y = footprint
                grid_width, grid_height = patch_mask.shape[::-1]
                patch_size = (width / grid_width, height / grid_height)
                waiting_for_depth = preview.focal_length_px is not None and rolling_depth is None
                if waiting_for_depth:
                    target.centers.clear()
                    target.standstill_areas.clear()
                else:
                    center_deadband_px = None
                    if preview.focal_length_px is not None:
                        # Convert 25 cm of lateral travel at the target's estimated range to image pixels.
                        center_deadband_px = CENTER_DEADBAND_M * preview.focal_length_px / rolling_depth
                    direction = target.update_motion(footprint, patch_size, preview.captured_at,
                                                     center_deadband_px=center_deadband_px)
                footprint_label = f"Center ({x:.0f}, {y:.0f})"
                if target.reference_area is not None:
                    footprint_label = f"Avg {target.reference_area:,.0f} px | {footprint_label}"
                draw_match(panels, pixel_mask, (x, y))

    dino_ms, depth_ms = round(preview.dino_ms), round(preview.depth_ms)
    timings = f"DINO {dino_ms} ms | Depth {depth_ms} ms"
    elapsed = f"Parallel elapsed {preview.elapsed_ms:.0f} ms"
    if preview.focal_length_px is None:
        center_filter = f"Standstill radius {CENTER_DEADBAND_PATCHES:g} patch"
    else:
        center_filter = f"Standstill radius {CENTER_DEADBAND_M:.2f} m (est.)"
    image = make_status_preview(camera_label, match_label, depth_label, rolling_label, timings, elapsed,
                                footprint_label=footprint_label,
                                last_direction=target.last_direction if target is not None else None,
                                center_filter=center_filter)
    if footprint is not None:
        if waiting_for_depth:
            draw_text(image, "Waiting for depth to check movement", (DINO_TEXT_X, DISPLAY_SIZE + 103), STATUS_MUTED)
        elif direction is not None:
            draw_text(image, f"Moving {direction}", (DINO_TEXT_X, DISPLAY_SIZE + 103), STATUS_ACCENT)
        elif target.reference_area is None:
            draw_text(image, "Establishing baseline", (DINO_TEXT_X, DISPLAY_SIZE + 103), STATUS_MUTED)
        else:
            standstill_changes = tuple(target.area_changes)
    image[:DISPLAY_SIZE] = np.hstack(panels)
    return image, depth_captured_at, standstill_changes


def stamp_status(image, captured_at, now, standstill_changes):
    if captured_at is None and standstill_changes is None:
        return image
    aged = image.copy()
    if captured_at is not None:
        draw_text(aged, f"Latest reading {now - captured_at:.1f} s old", (DEPTH_TEXT_X, DISPLAY_SIZE + 103), STATUS_MUTED)
    if standstill_changes is not None:
        cutoff = now - LAST_CHANGE_MIN_AGE_S
        last_change = next((delta for timestamp, delta in reversed(standstill_changes) if timestamp <= cutoff), None)
        prefix = "Standstill | Last change"
        x, y = DINO_TEXT_X, DISPLAY_SIZE + 103
        scale = 0.45
        draw_text(aged, prefix, (x, y), STATUS_MUTED, scale)
        (width, _), _ = cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x += width + 8
        if last_change is None:
            draw_text(aged, "--", (x, y), STATUS_MUTED, scale)
        else:
            center_y = y - 5
            sign = -1 if last_change > 0 else 1
            triangle = np.array([(x + 4, center_y + 4 * sign),
                                 (x, center_y - 3 * sign),
                                 (x + 8, center_y - 3 * sign)], dtype=np.int32)
            cv2.fillConvexPoly(aged, triangle, STATUS_ACCENT, cv2.LINE_AA)
            draw_text(aged, f"{last_change:+,d} px", (x + 13, y), STATUS_ACCENT, scale)
    return aged


def submit_frame(cap, dino_worker, depth_worker, *, fx=None, hfov=None):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Camera read failed")
    captured_at = perf_counter()
    if hfov is not None:
        # The center crop preserves pixel scale. The quoted field of view covers the original frame.
        fx = frame.shape[1] / (2 * tan(radians(hfov) / 2))
    view = np.ascontiguousarray(center_square(frame))
    submitted_at = perf_counter()
    dino = dino_worker.submit(predict_in_worker, view)
    depth = depth_worker.submit(predict_in_worker, view)
    return PendingFrame(view, captured_at, submitted_at, dino, depth, fx)


def run_preview(weights, *, record=False, fx=None, hfov=None):
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_V4L2)
    writer = None
    window_open = False
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {CAMERA}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if record:
            writer = cv2.VideoWriter("dino_depth_recording.avi", cv2.VideoWriter_fourcc(*"MJPG"),
                                     RECORDING_FPS, PREVIEW_SIZE)
            if not writer.isOpened():
                raise RuntimeError("Could not open dino_depth_recording.avi")

        displayed = None
        target = None
        clicked = None

        def on_click(event, x, y, _flags, _param):
            nonlocal clicked
            if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < DISPLAY_SIZE and 0 <= y < DISPLAY_SIZE:
                clicked = (x, y)

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        window_open = True
        cv2.setMouseCallback(WINDOW, on_click)
        image = make_status_preview("Waiting for the first frame...", "Loading model...", "Loading model...")
        cv2.imshow(WINDOW, image)
        depth_captured_at = next_refresh_at = standstill_changes = None
        refresh_interval = 1 / RECORDING_FPS

        dino_cores, depth_cores = model_core_pairs()
        if dino_cores:
            print(f"DINO CPU cores {dino_cores} | YOLO CPU cores {depth_cores}", flush=True)
        spawn = get_context("spawn")
        # One long-lived process per model. Both receive the same cropped frame.
        with (
            ProcessPoolExecutor(1, mp_context=spawn, initializer=initialize_worker,
                                initargs=(load_dino, dino_cores)) as dino_worker,
            ProcessPoolExecutor(1, mp_context=spawn, initializer=initialize_worker,
                                initargs=(load_depth, depth_cores, weights)) as depth_worker,
        ):
            startup = (dino_worker.submit(os.getpid), depth_worker.submit(os.getpid))
            pending = None
            while True:
                key = cv2.waitKey(10) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and displayed is not None:
                    filename = "dino_depth.jpg"
                    snapshot = stamp_status(image, depth_captured_at, perf_counter(), standstill_changes)
                    if not cv2.imwrite(filename, snapshot):
                        raise RuntimeError(f"Could not save {filename}")
                    print(f"Saved {filename}", flush=True)

                redraw = False
                if key == ord("r"):
                    target = None
                    clicked = None
                    redraw = True
                if clicked is not None:
                    if displayed is not None:
                        target = select_target(displayed.features, *clicked)
                        redraw = True
                    clicked = None

                if pending is None and all(task.done() for task in startup):
                    for task in startup:
                        task.result()
                    pending = submit_frame(cap, dino_worker, depth_worker, fx=fx, hfov=hfov)
                elif pending is not None and pending.done():
                    displayed = pending.result()
                    pending = submit_frame(cap, dino_worker, depth_worker, fx=fx, hfov=hfov)
                    redraw = True
                updated = render(displayed, target) if redraw and displayed is not None else None

                now = perf_counter()
                refresh_status = False
                # Hold the previous preview for recording times that have elapsed.
                while next_refresh_at is not None and next_refresh_at <= now:
                    if writer is not None:
                        writer.write(stamp_status(image, depth_captured_at, next_refresh_at, standstill_changes))
                    next_refresh_at += refresh_interval
                    refresh_status = depth_captured_at is not None or standstill_changes is not None
                if updated is not None:
                    image, depth_captured_at, standstill_changes = updated
                    if next_refresh_at is None:
                        if writer is not None:
                            writer.write(stamp_status(image, depth_captured_at, now, standstill_changes))
                        next_refresh_at = now + refresh_interval
                if updated is not None or refresh_status:
                    cv2.imshow(WINDOW, stamp_status(image, depth_captured_at, perf_counter(), standstill_changes))
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        if window_open:
            cv2.destroyWindow(WINDOW)


def validate_calibration(fx, hfov):
    if fx is not None and hfov is not None:
        raise ValueError("Use either fx or hfov.")
    if fx is not None and (not isfinite(fx) or fx <= 0):
        raise ValueError("fx must be a positive, finite focal length in pixels.")
    if hfov is not None and not 0 < hfov < 180:
        raise ValueError("hfov must be between 0 and 180 degrees.")


def run(*, record: bool = False, weights: str | Path | None = None,
        fx: float | None = None, hfov: float | None = None) -> None:
    """Run the camera preview from the main thread until the user quits."""
    validate_calibration(fx, hfov)
    path = Path(__file__).resolve().with_name("yolo26n-depth.pt")
    if weights is not None:
        path = Path(weights).expanduser()
    run_preview(path, record=record, fx=fx, hfov=hfov)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Path to an existing YOLO26n depth checkpoint.")
    parser.add_argument("--record", action="store_true", help="Save the preview to dino_depth_recording.avi.")
    focal = parser.add_mutually_exclusive_group()
    focal.add_argument("--fx", type=float, help="Horizontal focal length in pixels at the capture resolution.")
    focal.add_argument("--hfov", type=float, help="Horizontal field of view in degrees before cropping.")
    args = parser.parse_args()
    if args.weights is not None and not args.weights.expanduser().is_file():
        parser.error(f"Weights file does not exist: {args.weights}")
    try:
        validate_calibration(args.fx, args.hfov)
    except ValueError as error:
        parser.error(str(error))
    run(record=args.record, weights=args.weights, fx=args.fx, hfov=args.hfov)


if __name__ == "__main__":
    main()
