"""The third-party notices name every vendored component; the wheel ships their license texts."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "src" / "libactionet"
NOTICES = [ROOT / "THIRD_PARTY_NOTICES.md", CORE / "THIRD_PARTY_NOTICES.md"]


def _vendored():
    with open(CORE / "vendor" / "vendored.toml", "rb") as f:
        return tomllib.load(f)


def _components():
    table = _vendored()
    names = [name for name in table if name != "notices"]
    return names + list(table.get("notices", {}))


def _license_files():
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["license-files"]


@pytest.mark.parametrize("notice", NOTICES, ids=lambda p: str(p.relative_to(ROOT)))
def test_notices_name_every_vendored_component(notice):
    text = notice.read_text().lower()
    missing = [name for name in _components() if name.lower() not in text]
    assert not missing, f"{notice.name} does not name {missing}"


@pytest.mark.parametrize("notice", NOTICES, ids=lambda p: str(p.relative_to(ROOT)))
def test_notices_name_no_removed_code(notice):
    assert not re.search(r"uwot|pcg", notice.read_text(), re.IGNORECASE)


def test_the_parent_notices_name_pybind11():
    assert "pybind11" in NOTICES[0].read_text()


def test_license_files_exist_and_cover_the_vendored_license_texts():
    listed = _license_files()
    for path in listed:
        assert (ROOT / path).is_file(), path
    expected = {
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "src/libactionet/LICENSE",
        "src/libactionet/THIRD_PARTY_NOTICES.md",
    }
    table = _vendored()
    for name, entry in table.items():
        if name == "notices":
            expected |= {f"src/libactionet/{notice['file']}" for notice in entry.values()}
            continue
        for committed in entry.get("files", {}):
            if re.match(r"(LICENSE|NOTICE)", Path(committed).name):
                expected.add(f"src/libactionet/{committed}")
    assert expected <= set(listed), sorted(expected - set(listed))
