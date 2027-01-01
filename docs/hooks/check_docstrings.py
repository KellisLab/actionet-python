"""Check the docstrings of the public API against ``context/DOCSTRING_STYLE.md``.

Run from the repository root, with the docs dependencies installed::

    python docs/hooks/check_docstrings.py                  # every documented object
    python docs/hooks/check_docstrings.py reduce_kernel io.open_backed_operator_for

Names are relative to ``actionet``. The objects checked by default are those that the API pages
render (``::: actionet.<name>`` in ``docs/api/*.md``). Errors break the rules of the style guide;
"review" lines flag words that often mark content for maintainers, to be read by a person.
Exit status 1 if there is an error.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import griffe

ROOT = Path(__file__).resolve().parents[2]

_SPHINX_ROLE = re.compile(r":(?:func|class|meth|mod|attr|data|exc|obj|ref|py:\w+):`")
_REVIEW = re.compile(
    r"\b(?:P\d+(?:\.\d+)?|D\d{1,2}|DECISIONS|plans/|20\d\d-\d\d-\d\d|used to|no longer|"
    r"historical|previously|rollback|rollout|ACTIONET_\w+|_core\b|actionet-r|R parity|"
    r"TODO|FIXME|user decision|decided)\b"
)
_PRIVATE_REF = re.compile(r"`[\w.]*\._\w+`|`_\w+`")


def documented_paths() -> list[str]:
    paths = []
    for page in sorted((ROOT / "docs" / "api").glob("*.md")):
        paths += re.findall(r"^::: +(actionet(?:\.\w+)+)\s*$", page.read_text(), re.MULTILINE)
    return paths


def _get(package: griffe.Module, path: str):
    obj = package
    for part in path.split(".")[1:]:
        obj = obj[part]
    try:
        return obj.final_target if obj.is_alias else obj
    except griffe.AliasResolutionError:
        return None


def check(package: griffe.Module, path: str) -> tuple[list[str], list[str]]:
    """Return (errors, review notes) for one object."""
    obj = _get(package, path)
    if obj is None:
        return [], ["defined in the C++ extension; documented by hand"]
    errors, review = [], []
    doc = obj.docstring
    if doc is None:
        return ["no docstring"], []
    text = doc.value
    summary = text.strip().split("\n\n")[0]
    if "\n" in summary:
        errors.append("summary is longer than one line")
    if not summary.endswith("."):
        errors.append("summary does not end with a period")
    if len(summary) > 100:
        errors.append(f"summary has {len(summary)} characters (at most 100)")
    for match in _SPHINX_ROLE.finditer(text):
        errors.append(f"Sphinx role {match.group(0)!r}: use a cross-reference [`name`][actionet.name]")
    for match in _PRIVATE_REF.finditer(text):
        review.append(f"private name {match.group(0)}")
    for match in sorted({m.group(0) for m in _REVIEW.finditer(text)}):
        review.append(f"maintainer word {match!r}")

    sections = doc.parse("numpy", warnings=False)
    kinds = [s.kind.value for s in sections]
    func = obj.parameters if obj.is_function else (
        obj.members["__init__"].parameters if "__init__" in obj.members else None
    )
    if func is not None:
        params = [p.name for p in func if p.name not in ("self", "cls")]
        documented = [p.name for s in sections if s.kind.value == "parameters" for p in s.value]
        documented = [n.lstrip("*") for n in documented]
        params = [n.lstrip("*") for n in params]
        for name in params:
            if name not in documented:
                errors.append(f"parameter {name!r} is not documented")
        for name in documented:
            if name not in params:
                errors.append(f"documented parameter {name!r} is not in the signature")
        if documented and documented != [n for n in params if n in documented]:
            errors.append("parameters are not documented in signature order")
    if obj.is_function and "returns" not in kinds and "yields" not in kinds:
        returns = obj.returns
        if returns is not None and str(returns) not in ("None", "'None'"):
            errors.append("no Returns section")
    return errors, review


def main(argv: list[str]) -> int:
    package = griffe.load("actionet", search_paths=[str(ROOT / "src")], resolve_aliases=False)
    paths = [f"actionet.{name}" for name in argv] or documented_paths()
    failed = False
    for path in paths:
        errors, review = check(package, path)
        failed |= bool(errors)
        for line in errors:
            print(f"{path}: error: {line}")
        for line in review:
            print(f"{path}: review: {line}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
