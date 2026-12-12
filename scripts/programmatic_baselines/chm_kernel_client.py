"""Loaded into each isolated kernel. The socket is bound to the current question."""

import builtins as _chm_builtins
import json as _chm_json
import socket as _chm_socket


class CHMTransportError(RuntimeError):
    """The broker could not be reached or did not send a complete response."""


def _chm_request(payload):
    previous = getattr(_chm_builtins, "_ae4_chm_transport_failure", None)
    if previous is not None:
        raise CHMTransportError(previous["error"])
    # Serialization/type errors in model-supplied arguments are program errors.
    data = _chm_json.dumps(payload, allow_nan=False).encode() + b"\n"
    if len(data) > 16384:  # Same request limit as the host broker.
        raise ValueError("CHM request arguments exceed the message size limit")
    try:
        with _chm_socket.socket(_chm_socket.AF_UNIX, _chm_socket.SOCK_STREAM) as sock:
            sock.settimeout(30)
            sock.connect("/ae4/chm.sock")
            sock.sendall(data)
            with sock.makefile("rb") as stream:
                answer = stream.readline(65537)
        if len(answer) > 65536 or not answer.endswith(b"\n"):
            raise CHMTransportError("incomplete response from the CHM broker")
        reply = _chm_json.loads(answer)
        if not isinstance(reply, dict) or not isinstance(reply.get("success"), bool):
            raise CHMTransportError("invalid response from the CHM broker")
    except (OSError, CHMTransportError, _chm_json.JSONDecodeError, UnicodeDecodeError) as exc:
        detail = f"CHM transport: {type(exc).__name__}: {exc}"
        # The host reads this per-question sentinel even if generated code
        # caught the exception and tried to submit an answer.
        _chm_builtins._ae4_chm_transport_failure = {"request": payload, "error": detail}
        raise CHMTransportError(detail) from exc
    return reply


def _chm_measure(name, subimage_key, coordinates, candidate_or_point_id):
    # Accept NumPy scalar coordinates as well as Python numbers.
    coordinates = {k: v.item() if hasattr(v, "item") else v for k, v in coordinates.items()}
    args = dict(subimage_key=subimage_key, **coordinates)
    if candidate_or_point_id is not None:
        args["candidate_or_point_id"] = candidate_or_point_id
    return _chm_request({"tool": name, "args": args})


def get_chm_point_depth(subimage_key, col, row, *, candidate_or_point_id=None):
    return _chm_measure("get_chm_point_depth", subimage_key, dict(col=col, row=row), candidate_or_point_id)


def get_chm_box_depth(subimage_key, c0, r0, c1, r1, *, candidate_or_point_id=None):
    return _chm_measure("get_chm_box_depth", subimage_key, dict(c0=c0, r0=r0, c1=c1, r1=r1), candidate_or_point_id)


def get_chm_circle_depth(subimage_key, col, row, radius, *, candidate_or_point_id=None):
    return _chm_measure("get_chm_circle_depth", subimage_key, dict(col=col, row=row, radius=radius), candidate_or_point_id)


def chm_overlay(image, subimage_key, panel_rect):
    """Return a copy of the supplied PIL preview annotated with actual queries.

    panel_rect is the visually identified data panel in preview pixels, excluding
    titles/legends. Positions scale separately in x/y to that displayed panel.
    """
    from PIL import ImageDraw

    history = _chm_request({"op": "history"})
    cols, rows = history["sizes"][subimage_key]
    left, top, right, bottom = panel_rect
    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
        raise ValueError("panel_rect must locate a panel inside the preview")
    sx, sy = (right - left) / cols, (bottom - top) / rows
    picture = image.convert("RGB").copy()
    layer = picture.crop((int(left), int(top), int(right), int(bottom)))
    draw = ImageDraw.Draw(layer)
    for q in history["trace"]:
        a = q["args"]
        if not q["executed"] or a.get("subimage_key") != subimage_key:
            continue
        if "c0" in a:
            x, y = sx * a["c0"], sy * a["r0"]
            draw.rectangle((x, y, max(x, sx * a["c1"] - 1), max(y, sy * a["r1"] - 1)), outline="red", width=2)
        else:
            x, y = sx * (a["col"] + 0.5), sy * (a["row"] + 0.5)
            rx = a["radius"] * sx if "radius" in a else 3
            ry = a["radius"] * sy if "radius" in a else 3
            draw.ellipse((x-rx, y-ry, x+rx, y+ry), outline="red", width=2)
        draw.text((x+2, y+2), str(q["index"]), fill="red")
    picture.paste(layer, (int(left), int(top)))
    return picture
