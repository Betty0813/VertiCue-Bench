"""Provide host-side access to the registered CHM measurements for the current question."""

import json
import math
import os
from pathlib import Path
import re
import socketserver
import sys
import tempfile
import threading
from functools import lru_cache


PARAMS = {
    "get_chm_point_depth": ("col", "row"),
    "get_chm_box_depth": ("c0", "r0", "c1", "r1"),
    "get_chm_circle_depth": ("col", "row", "radius"),
}
STATS = ("mean", "median", "std", "p10", "p90", "min", "max", "var")
MAX_LINE = 16384


@lru_cache(maxsize=1)
def _project_tools():
    # Use the same path resolver (including /data/chm fallback) as Tool-once.
    eval_dir = Path(os.environ.get("WILDBENCH_ROOT", str(__import__("pathlib").Path(__file__).resolve().parents[2]))) / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    import utils as original
    import chm_tool

    if not all(name in original._TOOL_FUNCTIONS for name in PARAMS):
        raise RuntimeError("VertiCue-Bench CHM tools are unavailable; check rasterio/scipy and the eval path")
    return original, chm_tool


class _Request(socketserver.StreamRequestHandler):
    timeout = 4.0

    def handle(self):
        raw = self.rfile.readline(MAX_LINE + 1)
        try:
            if len(raw) > MAX_LINE or not raw.endswith(b"\n"):
                raise ValueError("request length")
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("request type")
            answer = self.server.broker.dispatch(payload)
        except (ValueError, TypeError, RecursionError):
            answer = {"success": False, "error": "invalid measurement request"}
        self.wfile.write(json.dumps(answer, allow_nan=False).encode() + b"\n")


class Broker:
    """Mount only socket_path into ONE isolated question kernel at /ae4/chm.sock."""

    def __init__(self, qid, budget=12):
        if not re.fullmatch(r"l[1-5]_[1-4]_[0-9]+", qid):
            raise ValueError("Unknown VertiCue-Bench question ID format")
        if type(budget) is not int or budget <= 0:
            raise ValueError("Expected positive integer measurement budget")
        self.qid = qid
        self.budget = budget
        self.trace = []
        self.denied_over_budget = 0
        self.infrastructure_errors = []
        original, chm = _project_tools()
        self._functions = original._TOOL_FUNCTIONS
        # Only announce valid public panel labels and raster dimensions. Source
        # paths, crop translations, GT, semantic fields and debug stay on host.
        keys = original._subimage_enum_for_task(qid)
        self.sizes = {k: tuple(chm._resolve_chm_context(qid, k)["crop_size_wh"]) for k in keys}
        self.bootstrap = Path(__file__).with_name("chm_kernel_client.py").read_text(encoding="utf-8")
        sizes = ", ".join(f"{k}={w}x{h}" for k, (w, h) in self.sizes.items())
        panel_keys = [repr(key) for key in self.sizes]
        panel_arg = panel_keys[0] if len(panel_keys) == 1 else "subimage_key"
        if qid.startswith("l4_1_"):
            grid = "A-D use the SAME full-image grid; choose a location on the displayed full image. "
        elif qid.startswith("l4_2_"):
            grid = "Choose the displayed CHM patch by its panel key and use coordinates LOCAL to that cropped patch. "
        else:
            grid = "Use coordinates on the displayed panel identified by subimage_key. "
        self.instructions = (
            "Use coordinates on the depicted CHM/RGB panel's native pixel grid (width x height), "
            "not the entire composite preview. Panel keys and sizes on this item: "
            + sizes + ". Origin is upper left; x/col increases right, y/row increases down. "
            + grid +
            "Supply explicit integer coordinates on every call. A panel key selects a displayed image, not an automatic target ROI. "
            f"Pass the panel key as the first argument, using the exact spelling shown ({', '.join(panel_keys)}). "
            f"Use get_chm_point_depth({panel_arg}, col, row), get_chm_box_depth({panel_arg}, c0, r0, c1, r1) "
            f"(right/bottom exclusive), or get_chm_circle_depth({panel_arg}, col, row, radius) (radius in pixels, disk clipped at image edges). "
            "Calls return a dict with success, then point_is_valid and point_height for a point, "
            "or mean, median, std, p10, p90, min, max, var for a box/disk. Heights and std are in metres, var in square metres. "
            "None means no valid height. Optionally pass candidate_or_point_id='your_label' as a keyword "
            "to record your own object association. It does not choose or locate a region. "
            f"The shared allowance for the whole question is {budget} measurement requests including invalid calls. "
            "To overlay actual past queries, use show(chm_overlay(image, subimage_key, (left,top,right,bottom))) "
            "where image is the original PIL preview and the four numbers locate the displayed panel in preview pixels."
        )

    def __enter__(self):
        # Keeping the host parent directory private allows multiple identical
        # kernel mount points without exposing any other item's socket.
        self._temp = tempfile.TemporaryDirectory(prefix="ae4-", dir="/tmp")
        self.socket_path = Path(self._temp.name) / "chm.sock"
        try:
            self._server = socketserver.UnixStreamServer(str(self.socket_path), _Request)
            self._server.broker = self
            self.socket_path.chmod(0o600)
            self._worker = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            self._worker.start()
        except BaseException:
            self._temp.cleanup()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._server.shutdown()
        self._server.server_close()
        self._worker.join()
        self._temp.cleanup()

    def dispatch(self, payload):
        # Single-threaded UnixStreamServer makes the budget cumulative/atomic
        # even when generated code creates threads or opens the socket itself.
        if payload == {"op": "history"}:
            return {"success": True, "trace": self.trace, "sizes": self.sizes}
        if len(self.trace) >= self.budget:
            self.denied_over_budget += 1
            return {"success": False, "error": "measurement budget exhausted"}
        entry = {"index": len(self.trace) + 1, "tool": None, "args": {}, "executed": False}
        self.trace.append(entry)
        try:
            result = self._measure(payload, entry)
        except ValueError as error:
            result = {"success": False, "error": str(error)}
        except Exception as error:
            self.infrastructure_errors.append(f"{type(error).__name__}: {error}")
            result = {"success": False, "error": "CHM data/tool unavailable"}
        entry["result"] = result
        return result

    def _measure(self, payload, entry):
        name = payload.get("tool")
        if not isinstance(name, str) or name not in PARAMS or set(payload) != {"tool", "args"}:
            raise ValueError("unknown tool or request fields")
        entry["tool"] = name
        args = payload["args"]
        fields = {*PARAMS[name], "subimage_key"}
        if not isinstance(args, dict) or set(args) not in (fields, fields | {"candidate_or_point_id"}):
            raise ValueError("missing or unexpected measurement arguments")
        panel = args["subimage_key"]
        if not isinstance(panel, str) or panel not in self.sizes:
            raise ValueError("use one of the displayed panel keys")
        label = args.get("candidate_or_point_id")
        if label is not None:
            if not isinstance(label, str) or len(label) > 120:
                raise ValueError("candidate_or_point_id must be a short label")
            entry["candidate_or_point_id"] = label
        coords = {}
        for key in PARAMS[name]:
            value = args[key]
            if type(value) not in (int, float) or abs(value) > 2**31-1 or not math.isfinite(value):
                raise ValueError("use finite raster pixel coordinates")
            coords[key] = int(value)   # Matches the existing tools' conversion.
        entry["args"] = {"subimage_key": panel, **coords}
        width, height = self.sizes[panel]
        if "c0" in coords:
            if not (0 <= coords["c0"] < coords["c1"] <= width and 0 <= coords["r0"] < coords["r1"] <= height):
                raise ValueError("box must satisfy 0 <= c0 < c1 <= width and 0 <= r0 < r1 <= height")
        else:
            if not (0 <= coords["col"] < width and 0 <= coords["row"] < height):
                raise ValueError("center/point outside the displayed panel")
            if "radius" in coords and coords["radius"] <= 0:
                raise ValueError("radius must be positive")
        entry["executed"] = True
        reply = self._functions[name](question_id=self.qid, **entry["args"])
        if not reply.get("success"):
            # Upstream errors may contain full paths/registration metadata.
            self.infrastructure_errors.append(str(reply.get("error", "CHM tool failed")))
            return {"success": False, "error": "CHM data/tool unavailable"}
        keys = ("point_is_valid", "point_height") if name == "get_chm_point_depth" else STATS
        return {"success": True, **{key: reply[key] for key in keys}}
