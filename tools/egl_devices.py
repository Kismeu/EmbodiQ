"""List the EGL devices MuJoCo can render on, with the index MUJOCO_EGL_DEVICE_ID takes.

    python tools/egl_devices.py

Without a usable GPU, Mesa's software device (llvmpipe, vendor "Mesa Project") renders
on the CPU: run with __EGL_VENDOR_LIBRARY_FILENAMES pointing at Mesa's vendor file
(env/setup_evaluator.sh prints the settings) and set MUJOCO_EGL_DEVICE_ID to its index.
"""
import ctypes
import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from OpenGL import EGL  # noqa: E402
from OpenGL.EGL.EXT.device_enumeration import eglQueryDevicesEXT  # noqa: E402
from OpenGL.EGL.EXT.platform_base import eglGetPlatformDisplayEXT  # noqa: E402
from OpenGL.EGL.EXT.platform_device import EGL_PLATFORM_DEVICE_EXT  # noqa: E402


def main() -> int:
    count = ctypes.c_int(0)
    devices = (EGL.EGLDeviceEXT * 16)()
    eglQueryDevicesEXT(16, devices, ctypes.pointer(count))
    for i in range(count.value):
        display = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT, devices[i], None)
        major, minor = EGL.EGLint(), EGL.EGLint()
        try:
            EGL.eglInitialize(display, ctypes.pointer(major), ctypes.pointer(minor))
            print(f"{i}: usable, EGL {major.value}.{minor.value}, {EGL.eglQueryString(display, EGL.EGL_VENDOR).decode()}")
        except Exception:   # noqa: BLE001  (a device this process may not open)
            print(f"{i}: not usable here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
