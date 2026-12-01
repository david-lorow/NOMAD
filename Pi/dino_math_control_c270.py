"""Follow a clicked target at crawl speed over the four-byte STM32 SPI link."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from enum import IntEnum
import json
from math import isfinite
from pathlib import Path
import struct
import sys
from threading import Event, Lock
from time import perf_counter, sleep

import cv2
import numpy as np

import dino_math as geometry
import dino_only_depth as dino


STOP_DISTANCE_M = 0.20
MAX_FRAME_AGE_S = 0.75
TARGET_LOSS_FRAMES = 3
MANUAL_HOLD_S = 0.40
SPI_INTERVAL_S = 0.02
WIRE_FLOAT = struct.Struct("<f")
DEFAULT_CONFIG = Path(__file__).with_name("c270_640x480.json")


class Speed(IntEnum):
    MAX = 1605
    FORWARD = 1545
    CRAWL = 1540
    STOP = 1515
    REVERSE = 1425


MANUAL_KEYS = {
    ord("m"): Speed.MAX,
    ord("f"): Speed.FORWARD,
    ord("c"): Speed.CRAWL,
    ord("v"): Speed.REVERSE,
}


class MotorLink:
    def __init__(self, spi):
        self.spi = spi
        self._lock = Lock()
        self._shutdown = Event()
        self._request = Speed.STOP, 0.0

    def transfer(self, speed):
        reply = self.spi.xfer2(list(WIRE_FLOAT.pack(speed)))
        if len(reply) != WIRE_FLOAT.size:
            raise RuntimeError("STM32 SPI reply must contain four bytes")
        return WIRE_FLOAT.unpack(bytes(reply))[0]

    def request(self, speed, expires_at=0.0):
        with self._lock:
            self._request = speed, expires_at

    def requested(self):
        with self._lock:
            return self._request

    def heartbeat(self):
        try:
            while not self._shutdown.is_set():
                speed, expires_at = self.requested()
                if perf_counter() >= expires_at:
                    speed = Speed.STOP
                reply = self.transfer(speed)
                # SPI is full duplex. This reply reports the previous PWM cycle.
                if not 999 <= reply <= 1999:
                    raise RuntimeError(f"Invalid ESC PWM in STM32 SPI reply: {reply!r}")
                self._shutdown.wait(SPI_INTERVAL_S)
        finally:
            try:
                self.transfer(Speed.STOP)
            except (OSError, RuntimeError) as error:
                print(f"Final SPI STOP transfer failed: {error}", file=sys.stderr)

    def shutdown(self):
        self.request(Speed.STOP)
        self._shutdown.set()


@contextmanager
def open_motor():
    try:
        import spidev
    except ImportError as error:
        raise RuntimeError("Install spidev in the Raspberry Pi Python environment") from error

    spi = spidev.SpiDev()
    spi.open(0, 0)
    try:
        spi.mode = 0
        spi.bits_per_word = 8
        spi.max_speed_hz = 100_000
        motor = MotorLink(spi)
        for _ in range(25):
            if motor.transfer(Speed.STOP) == Speed.STOP:
                break
            sleep(SPI_INTERVAL_S)
        else:
            raise RuntimeError("No neutral PWM reply from the four-byte STM32 firmware")

        with ThreadPoolExecutor(1, thread_name_prefix="spi") as io:
            worker = io.submit(motor.heartbeat)
            try:
                yield motor, worker
            finally:
                motor.shutdown()
                worker.result()
    finally:
        spi.close()


def draw_footer(camera_label, dino_label, last_direction, *, drive_enabled):
    width, height = dino.PREVIEW_SIZE
    image = np.full((height, width, 3), dino.STATUS_BACKGROUND, dtype=np.uint8)
    y = dino.DISPLAY_SIZE
    for row in (0, 39, 114):
        cv2.line(image, (0, y + row), (width - 1, y + row), dino.STATUS_BORDER, 1)
    cv2.line(image, (y, y), (y, y + 114), dino.STATUS_BORDER, 1)
    dino.draw_text(image, "Camera", (dino.CAMERA_TEXT_X, y + 27), scale=0.68, thickness=2)
    dino.draw_text(image, "DINOv3 Similarity", (dino.DINO_TEXT_X, y + 27), scale=0.68, thickness=2)
    dino.draw_text(image, camera_label, (dino.CAMERA_TEXT_X, y + 62), dino.STATUS_ACCENT)
    dino.draw_text(image, dino_label, (dino.DINO_TEXT_X, y + 62), dino.STATUS_MUTED)
    dino.draw_compass(image, last_direction)
    if drive_enabled:
        dino.draw_text(image, "M Max | F Medium | C Crawl | T Stop | V Reverse",
                       (dino.CAMERA_TEXT_X, y + 140), dino.STATUS_MUTED, 0.48)
    dino.draw_text(image, "R Reset | S Screenshot | Q Quit",
                   (dino.DINO_TEXT_X, y + 140), dino.STATUS_MUTED, 0.48)
    return image


class ControlView(geometry.GeometryView):
    window = "NOMAD | DINO Control"
    size = dino.PREVIEW_SIZE
    recording = "dino_math_control_c270_recording.avi"
    screenshot = "dino_math_control_c270.jpg"

    def __init__(self, max_frame_age=MAX_FRAME_AGE_S, *, preview_reason=None):
        self.max_frame_age = max_frame_age
        self.preview_reason = preview_reason
        self.motor = None
        self.following = False
        self.missing_frames = 0
        self.last_depth = None
        self.status = "Click the cap to follow"

    @contextmanager
    def session(self):
        if self.preview_reason is not None:
            yield
            return
        with open_motor() as (self.motor, self.spi_task):
            try:
                yield
            finally:
                self.motor = None

    def stop(self, status):
        self.following = False
        self.pause(status)

    def pause(self, status):
        self.status = status
        if self.motor is not None:
            self.motor.request(Speed.STOP)

    def on_exit(self):
        self.stop("Stopped")

    def on_key(self, key):
        if self.motor is None:
            return False
        if self.spi_task.done():
            self.spi_task.result()
        now = perf_counter()
        speed, expires_at = self.motor.requested()
        if speed != Speed.STOP and now >= expires_at:
            self.stop("Frame expired" if self.following else "Manual command expired")

        if key == ord("t"):
            self.stop("Stopped by key")
            return True
        if key in MANUAL_KEYS:
            self.following = False
            self.status = "Manual"
            self.motor.request(MANUAL_KEYS[key], now + MANUAL_HOLD_S)
            return True
        return False

    def on_selection(self, selected):
        self.following = selected and self.motor is not None
        self.missing_frames = 0
        self.last_depth = None
        self.pause("Waiting for target depth" if selected else "Click the cap to follow")

    def on_measurement(self, measurement, captured_at):
        found = measurement.area > 0
        self.missing_frames = 0 if found else self.missing_frames + 1
        depth_valid = found and not measurement.clipped and isfinite(measurement.z) and measurement.z > 0
        if depth_valid:
            self.last_depth = measurement.z, captured_at

        if not self.following:
            if found and self.status == "Target lost":
                self.status = "Target visible. Click to resume"
            return
        if not found:
            if self.missing_frames >= TARGET_LOSS_FRAMES:
                self.stop("Target lost")
            else:
                self.pause(f"Checking target ({self.missing_frames}/{TARGET_LOSS_FRAMES})")
        elif not depth_valid:
            self.pause("Waiting for measurable width")
        elif measurement.z <= STOP_DISTANCE_M:
            self.stop(f"Stopped: measured {measurement.z:.2f} m, {measurement.width:.0f} px wide")
        elif captured_at + self.max_frame_age > perf_counter():
            self.status = "Following target"
            self.motor.request(Speed.CRAWL, captured_at + self.max_frame_age)
        else:
            self.pause("Waiting for fresh depth")

    def loading(self, config):
        image = draw_footer("Waiting for the first frame...", "Loading DINOv3...", None,
                            drive_enabled=self.motor is not None)
        self.draw_command(image, perf_counter())
        return image

    def render(self, preview, selection, config, *, measurement=None, scores=None):
        panels = geometry.tracking_panels(preview, measurement, scores, colormap=cv2.COLORMAP_COOL)
        width, height = preview.image.shape[:2][::-1]
        grid_width, grid_height = preview.features.shape[:2][::-1]
        patch_width, patch_height = width / grid_width, height / grid_height
        label = "Click the cap to follow" if self.motor is not None else "Click the cap to measure"
        last_direction = None
        if selection is not None:
            target = selection.target
            label = "Measuring target..."
            if measurement is not None:
                if not measurement.area:
                    if self.missing_frames >= TARGET_LOSS_FRAMES:
                        label = "Target lost"
                        target.clear_readings()
                    else:
                        label = "Checking target..."
                else:
                    label = "Waiting for first depth"
                    if self.preview_reason is not None:
                        label = f"Width {measurement.width:.1f} px" if isfinite(measurement.width) else "Width unavailable"
                    target.update_motion((measurement.area, measurement.u, measurement.v),
                                         (patch_width, patch_height), preview.captured_at)
            last_direction = target.last_direction

        patch_label = f"Patch {patch_width:.1f} x {patch_height:.1f} px"
        image = draw_footer(label if self.last_depth is None else "", patch_label, last_direction,
                            drive_enabled=self.motor is not None)
        image[:dino.DISPLAY_SIZE] = np.hstack(panels)
        x, y = dino.DINO_TEXT_X, dino.DISPLAY_SIZE
        dino.draw_text(image, f"DINO {preview.dino_ms:.0f} ms", (x, y + 83), dino.STATUS_MUTED)
        if measurement is not None:
            dino.draw_text(image, f"C++ geometry {measurement.elapsed_ms:.1f} ms", (x, y + 103), dino.STATUS_MUTED)
        return image, self.last_depth

    def draw_command(self, image, now):
        if self.motor is None:
            label = f"Preview | {self.preview_reason}"
        else:
            speed, expires_at = self.motor.requested()
            if now >= expires_at:
                speed = Speed.STOP
            label = f"{speed.name} | {self.status}"
        dino.draw_text(image, label, (dino.CAMERA_TEXT_X, dino.DISPLAY_SIZE + 103), dino.STATUS_ACCENT)

    def stamp(self, image, captured_at, now, depth):
        stamped = image.copy()
        x, y = dino.CAMERA_TEXT_X, dino.DISPLAY_SIZE
        ages = f"Frame age {now - captured_at:.2f} s"
        if depth is not None:
            distance, measured_at = depth
            depth_age = now - measured_at
            current = measured_at == captured_at and depth_age < self.max_frame_age
            label = "Target" if current else "Last depth"
            dino.draw_text(stamped, f"{label} {distance:.3f} m", (x, y + 62), dino.STATUS_ACCENT)
            if not current:
                ages += f" | Depth age {depth_age:.2f} s"
        dino.draw_text(stamped, ages, (x, y + 83), dino.STATUS_MUTED)
        self.draw_command(stamped, now)
        return stamped


def find_c270_device():
    paths = Path("/dev/v4l/by-id").glob("usb-*-video-index0")
    for path in sorted(paths):
        name = path.name.lower()
        if ("c270" in name or "046d_0825" in name) and path.exists():
            return str(path)
    return None


def run(*, config=None, record=False, max_frame_age=MAX_FRAME_AGE_S, model_size=dino.MODEL_SIZE,
        camera_device=None):
    if config is None:
        config = geometry.Configuration(**json.loads(DEFAULT_CONFIG.read_text()))
    if camera_device is None and config.camera_backend == "v4l2" and config.camera_device is None:
        camera_device = find_c270_device()
    if camera_device is not None:
        config = replace(config, camera_device=camera_device)
    if not isfinite(max_frame_age) or max_frame_age <= 0:
        raise ValueError("max_frame_age must be positive and finite")
    preview_reason = None
    if config.fx is None:
        preview_reason = "Camera calibration required"
    elif config.target_width is None:
        preview_reason = "Set target_width for depth"
    geometry.run(config=config, record=record, view=ControlView(max_frame_age, preview_reason=preview_reason),
                 model_size=model_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Camera profile (default: c270_640x480.json).")
    parser.add_argument("--camera-device", help="V4L2 device path, such as /dev/video2.")
    parser.add_argument("--record", action="store_true", help=f"Save the preview to {ControlView.recording}.")
    parser.add_argument("--max-frame-age", type=float, default=MAX_FRAME_AGE_S,
                        help="Maximum age in seconds for automatic motion (default: %(default)s).")
    dino.add_model_size_argument(parser)
    args = parser.parse_args()
    try:
        config = geometry.Configuration(**json.loads(args.config.read_text()))
        run(config=config, record=args.record, max_frame_age=args.max_frame_age, model_size=args.model_size,
            camera_device=args.camera_device)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
