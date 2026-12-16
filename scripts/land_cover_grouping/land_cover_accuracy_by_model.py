"""Land-cover codes and path normalization for regional aggregation."""

LAND_COVER_ID_TO_NAME = {
    "11": "water",
    "21": "developed",
    "31": "barren",
    "41": "forest",
    "52": "shrubland",
    "71": "grassland",
    "81": "pasture",
    "82": "cultivated crop",
    "90": "wetland",
}


def normalize_data_path(p: str) -> str:
    """
    Unified path format, compatible:
    - data/VertiCueBench: chm/10-381/381/...
    - files.csv:     chm/10/381/...
    """
    p = (p or "").strip().replace("\\", "/")
    if not p:
        return p
    parts = p.split("/")
    if len(parts) >= 3 and parts[0] in {"chm", "naip"} and "-" in parts[1]:
        zone = parts[1].split("-")[0]
        return "/".join([parts[0], zone] + parts[2:])
    return p
