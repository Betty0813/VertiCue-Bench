"""Host bridge for the SpatialClaw Jupyter kernel on a Linux evaluation node."""
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys

from jupyter_client import AsyncKernelManager
from PIL import Image
from spatial_agent.kernel.manager import JupyterKernelManager


class CellTimeout(RuntimeError):
    pass


class IsolatedLauncher(AsyncKernelManager):
    def format_kernel_cmd(self, extra_arguments=None):
        # The connection file uses filesystem IPC. No TCP connection to the
        # host, including the inference endpoint, is available to the kernel.
        return [*self.launch_prefix, sys.executable, "-m", "ipykernel_launcher",
                "-f", self.connection_file, *(extra_arguments or [])]


class IsolatedKernel(JupyterKernelManager):
    def __init__(self, root, scratch, image_paths, broker_socket, timeout):
        super().__init__(timeout_sec=timeout)
        self.scratch = scratch
        self.program = None
        self.code_executions = 0
        ipc = scratch / "ipc"
        ipc.mkdir()
        self.show_dir = scratch / "shows"
        self.show_dir.mkdir()
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise RuntimeError("bubblewrap is required for the evaluation kernel")
        cmd = [bwrap, "--die-with-parent", "--new-session", "--unshare-all",
               "--clearenv", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        # Keep the submission code away from the project, home, outputs, host
        # processes and credentials. The Python environment is mounted by
        # component, so a base Conda installation never exposes its other envs.
        for directory in ("/usr", "/lib", "/lib64", "/bin"):
            if Path(directory).exists():
                cmd.extend(["--ro-bind", directory, directory])
        for runtime in dict.fromkeys((Path(sys.prefix), Path(sys.base_prefix))):
            if runtime == Path("/usr") or Path("/usr") in runtime.parents:
                continue
            for name in ("bin", "lib", "lib64", "share", "pyvenv.cfg"):
                item = runtime / name
                if item.exists():
                    cmd.extend(["--ro-bind", str(item), str(item)])
        cmd.extend(["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
                    "--ro-bind-try", "/etc/fonts", "/etc/fonts",
                    "--ro-bind", str(root / "spatial_agent"), "/opt/ae4/spatial_agent",
                    "--bind", str(ipc), str(ipc), "--dir", "/inputs",
                    "--ro-bind", str(broker_socket), "/ae4/chm.sock",
                    "--bind", str(self.show_dir), "/feedback/show_images",
                    "--dir", "/tmp/home", "--chdir", "/tmp/home",
                    "--setenv", "PATH", str(Path(sys.executable).parent) + ":/usr/bin:/bin",
                    "--setenv", "USER", "ae4", "--setenv", "LOGNAME", "ae4",
                    "--setenv", "HOME", "/tmp/home", "--setenv", "LANG", "C.UTF-8",
                    "--setenv", "PYTHONNOUSERSITE", "1", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
                    "--setenv", "PYTHONPATH", "/opt/ae4", "--setenv", "MPLBACKEND", "Agg",
                    "--setenv", "OPENBLAS_NUM_THREADS", "1"])
        self.preview_names = []
        for i, path in enumerate(image_paths):
            name = f"/inputs/preview_{i}"
            cmd.extend(["--ro-bind", str(Path(path).resolve(strict=True)), name])
            self.preview_names.append(name)
        self.launch_prefix = cmd + ["--"]

    async def start(self):
        ipc = self.scratch / "ipc"
        self._km = IsolatedLauncher(kernel_name="python3", transport="ipc",
                                    ip=str(ipc / "k"), connection_file=str(ipc / "connect.json"))
        self._km.launch_prefix = self.launch_prefix
        await self._km.start_kernel()
        self._kc = self._km.client()
        self._kc.start_channels()
        await self._kc.wait_for_ready(timeout=60)
        return str(self._km.kernel_id)

    async def execute(self, code, timeout=None):
        # Only user programs crossing the official execute_node -> kernel
        # boundary count. Format/safety rejections and harness cells do not.
        if self.program is not None and code is self.program:
            self.code_executions += 1
        result = await super().execute(code, timeout=timeout)
        # SpatialClaw normally resets the entire namespace on timeout. The
        # bounded protocol instead records the failure and keeps all traces.
        if result.error and result.error.startswith("Cell execution timed out after "):
            if not await self._km.is_alive():
                raise RuntimeError("The evaluation kernel exited before replying")
            if self.program is not None and code == self.program:
                raise CellTimeout(result.error)
            raise RuntimeError("The kernel did not respond to the evaluation harness")
        # A library can itself report "timed out" (e.g. a caught I/O error).
        # Avoid upstream's string-based namespace restart for that case too.
        if result.error and "timed out" in result.error.lower():
            result.error = re.sub("timed out", "timeout", result.error, flags=re.I)
        return result


def read_show_markers(stdout, directory, archive, step_index):
    """Read only upstream show() PNGs from this kernel's private directory."""
    records = []
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for match in re.finditer(r"^\[SHOW:(\{.*\})\]$", stdout, re.MULTILINE):
            try:
                meta = json.loads(match[1])
            except ValueError:
                continue
            if not isinstance(meta, dict) or not isinstance(meta.get("paths"), list):
                continue
            images = []
            for item in meta["paths"]:
                if not isinstance(item, str):
                    continue
                path = PurePosixPath(item)
                if (path.parent != PurePosixPath("/feedback/show_images")
                        or not re.fullmatch(r"show_\d+_img_\d+\.png", path.name)):
                    continue
                try:
                    fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=directory_fd)
                    with os.fdopen(fd, "rb") as stream:
                        if not stat.S_ISREG(os.fstat(fd).st_mode):
                            continue
                        with Image.open(stream, formats=["PNG"]) as im:
                            images.append(im.convert("RGB"))
                except (OSError, ValueError, Image.DecompressionBombError):
                    continue
                archive.mkdir(parents=True, exist_ok=True)
                images[-1].save(archive / f"step_{step_index}_{path.name}")
            if images:
                records.append({"show_id": str(meta.get("show_id", "")),
                                "label": str(meta.get("label", "")), "images": images,
                                "_paths": []})
    finally:
        os.close(directory_fd)
    return records
