"""Serve the native device runtime: device buffers and Triton launches.

Native algorithms (native/device_runtime.hpp) orchestrate their own kernels
and make every mathematical decision. This driver only owns PyTorch buffers,
moves bytes and launches kernels whose IR the native library emits. It is
installed per request by `replay_scope` and probes the device lazily, so an
automatic request pays no start-up cost unless native code asks for a
device. See native/DEVICE.md.
"""
import ctypes
import json

_I32, _I64 = ctypes.c_int32, ctypes.c_int64
_ALLOCATE = ctypes.CFUNCTYPE(_I64, _I64)
_RELEASE = ctypes.CFUNCTYPE(_I32, _I64)
_UPLOAD = ctypes.CFUNCTYPE(_I32, _I64, _I64, ctypes.c_void_p, _I64)
_DOWNLOAD = ctypes.CFUNCTYPE(_I32, _I64, _I64, ctypes.c_void_p, _I64)
_LAUNCH = ctypes.CFUNCTYPE(_I32, ctypes.c_char_p, ctypes.POINTER(_I32), _I32, ctypes.POINTER(_I32), _I32,
                           ctypes.POINTER(_I64), ctypes.POINTER(_I32), _I32)
_STAGE = ctypes.CFUNCTYPE(_I32, ctypes.c_char_p, ctypes.c_char_p)


class _Runtime(ctypes.Structure):
    _fields_ = [("version", _I32), ("mode", _I32), ("allocate", _ALLOCATE), ("release", _RELEASE),
                ("upload", _UPLOAD), ("download", _DOWNLOAD), ("launch", _LAUNCH), ("stage", _STAGE)]


MODES = {"auto": 1, "gpu": 2}


class DeviceRuntime:
    """One request's device memory and launch service for native code."""

    def __init__(self, scope):
        self.scope = scope
        self.device = None
        self.unavailable = None
        self.buffers = {}
        self.serial = 0
        self.launches = 0
        self.structure = _Runtime(1, MODES[scope.compute], _ALLOCATE(self._allocate), _RELEASE(self._release),
                                  _UPLOAD(self._upload), _DOWNLOAD(self._download), _LAUNCH(self._launch),
                                  _STAGE(self._stage))

    def pointer(self):
        return ctypes.cast(ctypes.pointer(self.structure), ctypes.c_void_p)

    def _guard(self, action, failed):
        try:
            return action()
        except Exception as exc:
            if self.unavailable is None:
                self.unavailable = str(exc) or type(exc).__name__
                self._fallback(f"Native device layer: {self.unavailable}")
            return failed
        except BaseException as exc:
            # Interruptions cannot cross a ctypes callback. The scope
            # re-raises them after the native operation returns.
            self.scope.interrupted = exc
            return failed

    def _torch_device(self):
        if self.device is None:
            if self.unavailable is not None:
                raise RuntimeError(self.unavailable)
            if self.scope.backend not in ("auto", "triton"):
                raise RuntimeError("The native device layer runs on Triton devices.")
            from .gpu_devices import triton_device
            device = triton_device(self.scope.index)
            if device is None:
                raise RuntimeError("Native device algorithms require a usable Triton device.")
            self.device = device
        return self.device["torch_device"]

    def _allocate(self, size):
        def allocate():
            import torch
            buffer = torch.empty(int(size), dtype=torch.uint8, device=self._torch_device())
            self.serial += 1
            self.buffers[self.serial] = buffer
            return self.serial
        return self._guard(allocate, 0)

    def _release(self, handle):
        self.buffers.pop(int(handle), None)
        return 0

    def _host(self, address, size):
        import torch
        return torch.frombuffer((ctypes.c_uint8 * size).from_address(address), dtype=torch.uint8)

    def _upload(self, handle, offset, source, size):
        def upload():
            from .triton_buffers import to_device
            target = self.buffers[int(handle)][offset:offset + size]
            target.copy_(to_device(self._host(source, size), target.device))
            return 0
        return self._guard(upload, 1)

    def _download(self, handle, offset, target, size):
        def download():
            from .triton_buffers import to_host
            host = to_host(self.buffers[int(handle)][offset:offset + size].contiguous())
            ctypes.memmove(target, host.data_ptr(), size)
            return 0
        return self._guard(download, 1)

    def _launch(self, name, parameters, count, grid, warps, words, kinds, arguments):
        def launch():
            from .gpu_devices import torch_device_context
            from .triton_ir import launch_kernel
            values = []
            for i in range(arguments):
                kind, first, second = kinds[i], words[2 * i], words[2 * i + 1]
                values.append(self.buffers[first][second:] if kind == 1 else int(first))
            device = self._torch_device()
            with torch_device_context(device):
                launch_kernel(name.decode("ascii"), tuple(parameters[i] for i in range(count)),
                              (grid[0], grid[1], grid[2]), *values, warps=int(warps))
            self.launches += 1
            return 0
        return self._guard(launch, 1)

    def _stage(self, operation, details):
        def stage():
            from .algebra_execution import current_execution, record_device_stage
            data = json.loads(details.decode("utf-8")) if details else {}
            device = self.scope.record_device("triton", self.device)
            if current_execution() is not None:
                record_device_stage(operation.decode("ascii"), "triton", device=device, **data)
            else:
                self.scope.device_stages.append(dict(operation=operation.decode("ascii"), backend="triton",
                                                     device=device, **data))
            return 0
        return self._guard(stage, 1)

    def _fallback(self, reason):
        # The host recomputes the operation. An explicit request records why.
        if self.scope.compute != "gpu":
            return
        from .algebra_execution import record_fallback
        if reason not in self.scope.reasons:
            self.scope.reasons.append(reason)
        record_fallback(reason)

    def finish(self):
        """Release the request's device buffers."""
        self.buffers.clear()
