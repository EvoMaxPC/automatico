"""Captura de pantalla pasiva (mss + OpenCV)."""

from cs2bot.capture.fps import FPSMeter, FrameLimiter
from cs2bot.capture.screen import CaptureError, ScreenCapture
from cs2bot.capture.stream import iter_frames

__all__ = ["CaptureError", "FPSMeter", "FrameLimiter", "ScreenCapture", "iter_frames"]
