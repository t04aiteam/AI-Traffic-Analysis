"""Deploy scripts must not name any container that is not ours (see vatm, vnpc)."""

import pathlib
import re

DEPLOY = pathlib.Path(__file__).resolve().parents[1] / "deploy"
OURS = re.compile(r"^(traffic-ai[\w.-]*|carry-rehearse-[\w.-]*)$")
FORBIDDEN = re.compile(r"vatm|vnpc", re.IGNORECASE)
NAMED = [
    re.compile(r"--name[ =]([\w.-]+)"),
    re.compile(
        r"docker (?:rm|stop|start|restart|kill|logs|top|port)\b"
        r"(?: -[-\w=]+)* ([A-Za-z][\w.-]*)"
    ),
    re.compile(r"docker rename ([\w.-]+) ([\w.-]+)"),
]


def literal_container_names(script: str) -> list[str]:
    """Container names a script spells out (variables such as $ctr are not literal)."""
    names = []
    for line in script.splitlines():
        for pattern in NAMED:
            for m in pattern.finditer(line):
                names += [g for g in m.groups() if "$" not in g]
    return names


def foreign_names(script: str) -> list[str]:
    return [n for n in literal_container_names(script) if not OURS.match(n)]


def test_scanner_catches_a_foreign_container():
    assert foreign_names("ssh box 'docker rm -f vatm_api'") == ["vatm_api"]
    assert foreign_names(
        "docker stop vnpc-worker && docker rename traffic-ai-7862 other"
    ) == ["vnpc-worker", "other"]
    assert foreign_names("docker run -d --name somebody-else -p 1:1 img") == [
        "somebody-else"
    ]
    assert (
        foreign_names(
            "docker rm -f traffic-ai-stage; docker run --name carry-rehearse-x img"
        )
        == []
    )


def test_deploy_and_site_scripts_name_only_our_containers():
    for rel in ("box222/deploy.sh", "site/site.sh"):
        text = (DEPLOY / rel).read_text()
        assert foreign_names(text) == [], rel
        assert literal_container_names(text) or rel == "site/site.sh", rel


def test_no_deploy_script_mentions_the_other_companys_containers():
    for p in DEPLOY.rglob("*.sh"):
        assert not FORBIDDEN.search(p.read_text()), p
