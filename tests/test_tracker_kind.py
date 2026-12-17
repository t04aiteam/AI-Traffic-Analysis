"""TRACKER / USE_DEEPSORT parsing at the env boundary.

Failure modes covered:
1. Neither variable set must keep the SORT default.
2. USE_DEEPSORT=true alone (deployed configs) must still pick DeepSORT.
3. USE_DEEPSORT=false is the compose default and must not block TRACKER=bytetrack.
4. TRACKER and USE_DEEPSORT disagreeing must fail loudly, naming both variables.
5. A typo in TRACKER must fail with the valid choices, not fall back to SORT.
"""

import pytest

from tracking.tracker_kind import TrackerKind, parse_tracker_kind


@pytest.mark.parametrize("tracker", [None, "", "  "])
@pytest.mark.parametrize("use_deepsort", [None, "", "false", "False", "0", "yes"])
def test_default_is_sort(tracker: str | None, use_deepsort: str | None) -> None:
    """Without a TRACKER and without USE_DEEPSORT=true the tracker is SORT.

    Args:
        tracker: TRACKER value.
        use_deepsort: USE_DEEPSORT value.
    """
    assert parse_tracker_kind(tracker, use_deepsort) is TrackerKind.SORT


@pytest.mark.parametrize("use_deepsort", ["true", "TRUE", " True "])
def test_use_deepsort_alias(use_deepsort: str) -> None:
    """USE_DEEPSORT=true alone selects DeepSORT.

    Args:
        use_deepsort: USE_DEEPSORT value.
    """
    assert parse_tracker_kind(None, use_deepsort) is TrackerKind.DEEPSORT


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ("sort", TrackerKind.SORT),
        ("deepsort", TrackerKind.DEEPSORT),
        ("bytetrack", TrackerKind.BYTETRACK),
        (" ByteTrack ", TrackerKind.BYTETRACK),
        ("DEEPSORT", TrackerKind.DEEPSORT),
    ],
)
def test_tracker_values_are_case_and_space_insensitive(
    raw: str, kind: TrackerKind
) -> None:
    """TRACKER parses to the matching kind.

    Args:
        raw: TRACKER value.
        kind: expected kind.
    """
    assert parse_tracker_kind(raw, None) is kind


@pytest.mark.parametrize("tracker", ["sort", "bytetrack"])
def test_use_deepsort_true_conflicts_with_other_tracker(tracker: str) -> None:
    """USE_DEEPSORT=true with a non-DeepSORT TRACKER fails and names both variables.

    Args:
        tracker: TRACKER value other than deepsort.
    """
    with pytest.raises(ValueError, match=r"TRACKER.*USE_DEEPSORT|USE_DEEPSORT.*TRACKER"):
        parse_tracker_kind(tracker, "true")


def test_use_deepsort_false_conflicts_with_deepsort() -> None:
    """TRACKER=deepsort with USE_DEEPSORT=false disagrees and fails."""
    with pytest.raises(ValueError, match="USE_DEEPSORT"):
        parse_tracker_kind("deepsort", "false")


def test_matching_values_agree() -> None:
    """TRACKER=deepsort with USE_DEEPSORT=true is consistent."""
    assert parse_tracker_kind("deepsort", "true") is TrackerKind.DEEPSORT


def test_use_deepsort_false_allows_bytetrack() -> None:
    """The compose default USE_DEEPSORT=false does not block TRACKER=bytetrack."""
    assert parse_tracker_kind("bytetrack", "false") is TrackerKind.BYTETRACK


def test_unknown_tracker_lists_choices() -> None:
    """A typo names the valid values."""
    with pytest.raises(ValueError, match="sort.*deepsort.*bytetrack"):
        parse_tracker_kind("bytetrak", None)


def test_service_rejects_the_removed_deepsort_option() -> None:
    """Interrogate 2026-12-17: api_test.py read core.deepsort and passed deepsort=False, now ignored."""
    from types import SimpleNamespace

    from utils.traffic_analysis import TrafficAnalysisService

    with pytest.raises(TypeError, match="opts.tracker"):
        TrafficAnalysisService(SimpleNamespace(deepsort=False))


def test_no_caller_still_passes_or_reads_deepsort() -> None:
    """No script builds the service with deepsort= or reads .deepsort."""
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[1]
    stale = [
        f"{p.relative_to(root)}:{n}"
        for d in ("scripts", "evals", "utils", "webapp")
        for p in sorted((root / d).rglob("*.py"))
        for n, line in enumerate(p.read_text().splitlines(), 1)
        if re.search(r"\bdeepsort=|\b(core|self|svc)\.deepsort\b", line)
    ]
    stale += [
        f"{name}:{n}"
        for name in ("main.py", "api_test.py")
        for n, line in enumerate((root / name).read_text().splitlines(), 1)
        if re.search(r"\bdeepsort=|\b(core|self|svc)\.deepsort\b", line)
    ]
    assert stale == []


@pytest.mark.parametrize("compose", ["docker-compose.yml", "docker-compose.dev.yml"])
@pytest.mark.parametrize("chosen", ["sort", "deepsort", "bytetrack"])
def test_compose_files_let_any_tracker_start(compose: str, chosen: str) -> None:
    """Interrogate 2026-12-17: compose set USE_DEEPSORT=false, so TRACKER=deepsort failed at startup."""
    import pathlib
    import re

    text = (pathlib.Path(__file__).resolve().parents[1] / compose).read_text()
    env = dict(re.findall(r"^\s+- (\w+)=(.*?)\s*$", text, re.M))
    tracker = re.sub(r"\$\{TRACKER:-[^}]*\}", chosen, env.get("TRACKER", ""))
    assert parse_tracker_kind(tracker, env.get("USE_DEEPSORT")).value == chosen
