"""Strategy registry for exercise trackers."""

from trackers.base import ExerciseTracker
from trackers.lunge import LungeTracker
from trackers.plank import PlankTracker
from trackers.pushup import PushupTracker
from trackers.squat import SquatTracker

TRACKER_REGISTRY: dict[str, type[ExerciseTracker]] = {
    "pushup": PushupTracker,
    "pushups": PushupTracker,
    "squat": SquatTracker,
    "squats": SquatTracker,
    "lunge": LungeTracker,
    "lunges": LungeTracker,
    "plank": PlankTracker,
    "planks": PlankTracker,
}


def normalize_exercise_name(name: str) -> str:
    """Normalize route/display exercise names to canonical singular keys."""
    key = name.strip().lower()
    mapping = {
        "pushups": "pushup",
        "pushup": "pushup",
        "squats": "squat",
        "squat": "squat",
        "lunges": "lunge",
        "lunge": "lunge",
        "planks": "plank",
        "plank": "plank",
    }
    if key not in mapping:
        raise ValueError(f"Unsupported exercise: {name}")
    return mapping[key]


def create_tracker(name: str) -> ExerciseTracker:
    """Instantiate a fresh tracker for the given exercise name."""
    key = name.strip().lower()
    tracker_cls = TRACKER_REGISTRY.get(key)
    if tracker_cls is None:
        raise ValueError(f"Unsupported exercise: {name}")
    return tracker_cls()
