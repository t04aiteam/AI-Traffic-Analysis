from enum import Enum


class TrackerKind(Enum):
    """Which multi-object tracker the service runs."""

    SORT = "sort"
    DEEPSORT = "deepsort"
    BYTETRACK = "bytetrack"


def parse_tracker_kind(tracker: str | None, use_deepsort: str | None) -> TrackerKind:
    """Resolve the TRACKER and legacy USE_DEEPSORT environment values.

    Blank TRACKER gives DEEPSORT when USE_DEEPSORT is "true", else SORT. Only the
    text "true" turns USE_DEEPSORT on, as before TRACKER existed. A set TRACKER must
    agree with a non-blank USE_DEEPSORT: on means deepsort, off means anything else.
    Raises ValueError for an unknown TRACKER or a contradiction.
    """
    deepsort_flag = use_deepsort is not None and use_deepsort.strip().lower() == "true"
    name = (tracker or "").strip().lower()
    if not name:
        return TrackerKind.DEEPSORT if deepsort_flag else TrackerKind.SORT
    try:
        kind = TrackerKind(name)
    except ValueError:
        choices = ", ".join(k.value for k in TrackerKind)
        raise ValueError(f"TRACKER={tracker!r} is not one of: {choices}") from None
    legacy_set = use_deepsort is not None and use_deepsort.strip() != ""
    if legacy_set and deepsort_flag != (kind is TrackerKind.DEEPSORT):
        raise ValueError(
            f"TRACKER={kind.value} contradicts USE_DEEPSORT={use_deepsort}: "
            "set TRACKER alone, or unset USE_DEEPSORT"
        )
    return kind
