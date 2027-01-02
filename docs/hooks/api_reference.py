"""MkDocs hook for the API reference pages.

- ``<!-- api-summary -->`` on a page under ``api/`` becomes a table of the objects that the page
  renders with ``::: actionet.<name>`` blocks, each with the first line of its docstring.
- ``<!-- api-index -->`` on ``api/index.md`` becomes those tables for every API page.
- Every name in ``actionet.__all__`` must be rendered on exactly one API page. A missing or
  repeated name is a warning, so ``mkdocs build --strict`` fails on it.
- Every rendered object must pass ``check_docstrings.py`` (``context/DOCSTRING_STYLE.md``); each
  error is a warning too.
- A class of the C++ extension is documented by hand, under a heading with the anchor
  ``{ #actionet.<path> }``; the first paragraph after the heading is its summary. griffe cannot
  read such a class, so the hook links its name in Raises sections itself.

The package is read with griffe, statically, like mkdocstrings reads it: the C++ extension does
not need to be built.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from pathlib import Path

import griffe

log = logging.getLogger("mkdocs.hooks.api_reference")

_BLOCK = re.compile(r"^::: +(actionet(?:\.\w+)+)\s*$", re.MULTILINE)
_HAND_WRITTEN = re.compile(r"^#+ .*\{ *#(actionet(?:\.\w+)+) *\}\s*$", re.MULTILINE)
_OBJECT = re.compile(f"{_BLOCK.pattern}|{_HAND_WRITTEN.pattern}", re.MULTILINE)
_SUMMARY_MARKER = "<!-- api-summary -->"
_INDEX_MARKER = "<!-- api-index -->"

_spec = importlib.util.spec_from_file_location(
    "check_docstrings", Path(__file__).with_name("check_docstrings.py")
)
_checker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_checker)

_package: griffe.Module | None = None
_pages: dict[str, tuple[str, list[str]]] = {}  # src path -> (title, rendered paths)
_hand_written: dict[str, str] = {}  # path -> summary, for classes documented by hand


def _raises_link(name: str, path: str) -> re.Pattern:
    """The plain name of ``path`` as the type of a Raises or Warns entry."""
    return re.compile(
        rf'(<li class="doc-section-item field-body">\s*)<code>(?:{re.escape(path)}|{name})</code>'
    )


def _summary(path: str) -> str:
    if path in _hand_written:
        return _hand_written[path]
    obj = _package
    for part in path.split(".")[1:]:
        obj = obj[part]
    try:
        doc = obj.docstring
    except griffe.AliasResolutionError:  # defined in the C++ extension
        doc = None
    if doc is None:
        log.warning("api_reference: %s has no docstring", path)
        return ""
    return " ".join(doc.value.strip().split("\n\n")[0].split())


def _table(paths: list[str]) -> str:
    rows = ["| Name | Description |", "| --- | --- |"]
    for path in paths:
        name = path.rsplit(".", 1)[1]
        rows.append(f"| [`{name}`][{path}] | {_summary(path)} |")
    return "\n".join(rows)


def on_config(config):
    global _package
    src = Path(config["config_file_path"]).parent / "src"
    _package = griffe.load("actionet", search_paths=[str(src)], resolve_aliases=False)
    return config


def _nav_paths(items) -> list[str]:
    """Page paths of a ``nav`` config, in order."""
    out = []
    for item in items or []:
        value = next(iter(item.values())) if isinstance(item, dict) else item
        if isinstance(value, list):
            out.extend(_nav_paths(value))
        elif isinstance(value, str):
            out.append(value)
    return out


def on_files(files, config):
    _pages.clear()
    _hand_written.clear()
    order = {path: i for i, path in enumerate(_nav_paths(config["nav"]))}
    pages = [f for f in files.documentation_pages() if f.src_uri.startswith("api/")]
    for file in sorted(pages, key=lambda f: order.get(f.src_uri, len(order))):
        text = Path(file.abs_src_path).read_text(encoding="utf-8")
        title = re.search(r"^# (.+)$", text, re.MULTILINE)
        paths = []
        for match in _OBJECT.finditer(text):
            path = match.group(1) or match.group(2)
            if match.group(2):
                rest = text[match.end() :].strip()
                _hand_written[path] = " ".join(rest.split("\n\n", 1)[0].split())
            paths.append(path)
        _pages[file.src_uri] = (title.group(1) if title else file.src_uri, paths)

    rendered: dict[str, list[str]] = {}
    for src_uri, (_, paths) in _pages.items():
        for path in paths:
            rendered.setdefault(path, []).append(src_uri)
    for name in _package.exports:
        name = str(name)
        if name.startswith("__"):
            continue
        where = rendered.get(f"actionet.{name}", [])
        if not where:
            log.warning("api_reference: actionet.%s is public but on no API page", name)
        elif len(where) > 1:
            log.warning("api_reference: actionet.%s is rendered on %s", name, ", ".join(where))
    for path in rendered:
        if path in _hand_written:
            continue
        errors, _ = _checker.check(_package, path)
        for error in errors:
            log.warning("api_reference: %s: %s", path, error)
    return files


def on_page_markdown(markdown, page, config, files):
    src_uri = page.file.src_uri
    if _SUMMARY_MARKER in markdown:
        markdown = markdown.replace(_SUMMARY_MARKER, _table(_pages[src_uri][1]))
    if _INDEX_MARKER in markdown:
        sections = []
        for uri, (title, paths) in _pages.items():
            if paths:
                link = Path(uri).relative_to("api").as_posix()
                sections.append(f"## [{title}]({link})\n\n{_table(paths)}")
        markdown = markdown.replace(_INDEX_MARKER, "\n\n".join(sections))
    return markdown


def on_page_content(html, page, config, files):
    for path in _hand_written:
        name = path.rsplit(".", 1)[1]
        link = f'<code><autoref identifier="{path}" optional>{name}</autoref></code>'
        html = _raises_link(name, path).sub(rf"\g<1>{link}", html)
    return html


# The icon of a hand-written heading is raw HTML, which Markdown keeps as a placeholder in the
# heading's text; autorefs copies that text into the title of the links to the heading.
_PLACEHOLDER_IN_TITLE = re.compile(r'(title=")(?:\x02?wzxhzdk:\d+\x03?)+ *')


def on_post_page(output, page, config):
    return _PLACEHOLDER_IN_TITLE.sub(r"\1", output)
