"""Class names and aliases for CholecTrack20."""

CLASS_NAMES = [
    "grasper",
    "bipolar",
    "hook",
    "scissors",
    "clipper",
    "irrigator",
    "specimen_bag",
]

_ALIASES = {
    "grasper": "grasper",
    "bipolar": "bipolar",
    "hook": "hook",
    "scissors": "scissors",
    "clipper": "clipper",
    "irrigator": "irrigator",
    "specimenbag": "specimen_bag",
    "specimen_bag": "specimen_bag",
    "specimen bag": "specimen_bag",
    "bag": "specimen_bag",
}


def normalize_class(value, offset: int = 0, names=CLASS_NAMES):
    """Return (class_id, class_name) for an int / numeric string / name, or (None, None)."""
    if isinstance(value, bool) or value is None:
        return None, None
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value.strip())
    if isinstance(value, (int, float)):
        idx = int(value) - offset
        if 0 <= idx < len(names):
            return idx, names[idx]
        return None, None
    if isinstance(value, str):
        key = value.strip().lower().replace("-", "_")
        name = _ALIASES.get(key) or _ALIASES.get(key.replace("_", " "))
        if name in names:
            return names.index(name), name
    return None, None
