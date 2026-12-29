"""Memory budget of resident backed operators.

A backed sparse operator can keep the decoded matrix in memory once it has read
it ("resident mode"); later passes over the matrix then read nothing. It does so
when the decoded matrix fits a byte budget. This module decides the budget. The
C++ core has no policy: it receives the number of bytes.

The default budget is::

    min(0.25 * memory limit, 0.5 * memory available now)

- *memory limit*: the smallest of the physical memory, the memory limit of the
  process's cgroup or of any of its parents (a SLURM job, a container), and the
  address-space limit of the process (``ulimit -v``, which some schedulers use
  as their memory limit).
- *memory available now*: ``MemAvailable`` of the machine, and inside a limited
  cgroup the limit minus what the cgroup uses, if that is smaller. File cache
  that is charged to the cgroup is not counted as used: the kernel gives it up
  under pressure, and ``MemAvailable`` treats the cache of the machine the same
  way. Under an address-space limit, also what is left of it.

What is read, all of it optional:

- ``/proc/meminfo`` (``MemTotal``, ``MemAvailable``);
- ``/proc/self/cgroup`` and ``/proc/self/mountinfo``, to find the cgroup
  directories; there ``memory.max``, ``memory.high``, ``memory.current`` and
  ``memory.stat`` (cgroup v2; above ``memory.high`` the kernel throttles the
  group, so it counts as a limit), or ``memory.limit_in_bytes``,
  ``memory.usage_in_bytes`` and ``memory.stat`` (the v1 memory controller);
- ``RLIMIT_AS`` and ``/proc/self/statm``.

The budget is a rule of thumb, not a reservation: the memory is taken during the
first pass of a solve, other processes can take theirs in the meantime, and
limits that are set by other means (memory binding, a scheduler that kills by
its own accounting) are not seen.

Platforms without ``/proc``: the physical memory comes from ``os.sysconf``
(macOS and other POSIX systems) or from ``GlobalMemoryStatusEx`` (Windows). The
available memory comes from ``psutil`` when it is installed and from
``GlobalMemoryStatusEx`` on Windows; otherwise it is unknown and the budget is
a quarter of the limit. If not even the physical memory can be found, the
budget is 0 and nothing is kept.

Every function takes its readers as arguments, so the policy is tested with
fake files.
"""

from __future__ import annotations

import numbers
import os
import re
import sys
from typing import Any, Callable, NamedTuple, Optional, Union

import numpy as np

#: Share of the memory limit that a resident matrix may take by default.
RESIDENT_LIMIT_FRACTION = 0.25
#: Share of the memory that is available now that a resident matrix may take.
RESIDENT_AVAILABLE_FRACTION = 0.5
#: Budget of ``resident=True``: larger than any matrix, so the matrix is kept.
RESIDENT_KEEP_ALWAYS = 2**64 - 1

# Limits at or above this are "no limit": cgroup v1 reports an unlimited group as
# 2**63 rounded down to a page, and some kernels as other huge values.
_UNLIMITED_BYTES = 1 << 60
# Parents to visit above the process's cgroup, at most.
_MAX_CGROUP_DEPTH = 64

ReadText = Callable[[str], Optional[str]]


def _read_text(path: str) -> Optional[str]:
    """Contents of a small text file, or None if it cannot be read."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except (OSError, ValueError):
        return None


def _parse_meminfo(text: Optional[str]) -> dict[str, int]:
    """``/proc/meminfo`` as bytes per field."""
    fields: dict[str, int] = {}
    for line in (text or "").splitlines():
        name, _, rest = line.partition(":")
        parts = rest.split()
        if not parts:
            continue
        try:
            value = int(parts[0])
        except ValueError:
            continue
        if len(parts) > 1 and parts[1].lower() == "kb":
            value *= 1024
        fields[name.strip()] = value
    return fields


def _parse_limit(text: Optional[str]) -> Optional[int]:
    """A cgroup limit in bytes, or None for "max", no file, or a value that means no limit."""
    if text is None:
        return None
    value = text.strip()
    if not value or value == "max":
        return None
    try:
        limit = int(value)
    except ValueError:
        return None
    if limit < 0 or limit >= _UNLIMITED_BYTES:
        return None
    return limit


def _parse_count(text: Optional[str]) -> Optional[int]:
    if text is None:
        return None
    try:
        value = int(text.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


def _parse_stat(text: Optional[str]) -> dict[str, int]:
    """``memory.stat``: one ``name value`` pair per line."""
    fields: dict[str, int] = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            fields[parts[0]] = int(parts[1])
        except ValueError:
            continue
    return fields


_OCTAL_ESCAPE = re.compile(r"\\([0-7]{3})")


def _unescape_mount(path: str) -> str:
    """Undo the octal escapes of ``/proc/self/mountinfo`` (a space is ``\\040``)."""
    return _OCTAL_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), path)


class _CgroupMount(NamedTuple):
    version: int  # 2, or 1 for the v1 hierarchy with the memory controller
    root: str  # the cgroup that the mount point shows
    mount_point: str


def _cgroup_mounts(mountinfo: Optional[str]) -> list[_CgroupMount]:
    """The cgroup v2 mounts and the v1 mounts of the memory controller."""
    mounts: list[_CgroupMount] = []
    for line in (mountinfo or "").splitlines():
        # "<id> <parent> <major:minor> <root> <mount point> <options> [optional fields] - <type> <source> <super options>"
        head, separator, tail = line.partition(" - ")
        fields = head.split()
        tail_fields = tail.split()
        if not separator or len(fields) < 5 or not tail_fields:
            continue
        fstype = tail_fields[0]
        root = _unescape_mount(fields[3])
        mount_point = _unescape_mount(fields[4])
        if fstype == "cgroup2":
            mounts.append(_CgroupMount(2, root, mount_point))
        elif fstype == "cgroup":
            super_options = tail_fields[2].split(",") if len(tail_fields) > 2 else []
            if "memory" in super_options:
                mounts.append(_CgroupMount(1, root, mount_point))
    return mounts


def _own_cgroups(proc_cgroup: Optional[str]) -> dict[int, str]:
    """The process's cgroup path per hierarchy kind: ``{2: path}`` and/or ``{1: path}`` (memory controller)."""
    paths: dict[int, str] = {}
    for line in (proc_cgroup or "").splitlines():
        # "<hierarchy id>:<controllers>:<path>"
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":
            paths.setdefault(2, path)
        elif "memory" in controllers.split(","):
            paths.setdefault(1, path)
    return paths


def _cgroup_directories(cgroup_path: str, mount: _CgroupMount) -> list[str]:
    """The directory of ``cgroup_path`` under ``mount`` and of its parents, up to the mount point.

    The mount point shows the cgroup ``mount.root``. A path below that root maps
    to a directory below the mount point. Any other path (the process is in a
    cgroup namespace, or the mount is a bind mount of another subtree) cannot
    be mapped; the mount point itself is then the only directory.
    """
    root = mount.root.rstrip("/")
    relative = ""
    if root == "":
        relative = cgroup_path
    elif cgroup_path == root or cgroup_path.startswith(root + "/"):
        relative = cgroup_path[len(root):]
    parts = [part for part in relative.split("/") if part not in ("", ".")]
    if ".." in parts:
        parts = []
    base = mount.mount_point.rstrip("/") or "/"
    directories = []
    for depth in range(len(parts), -1, -1):
        directories.append("/".join([base.rstrip("/"), *parts[:depth]]) or "/")
        if len(directories) > _MAX_CGROUP_DEPTH:
            break
    return directories


class CgroupLimit(NamedTuple):
    """One cgroup with a memory limit: the limit, and what is left of it now (None: unknown)."""

    limit: int
    available: Optional[int]
    directory: str


def cgroup_memory_limits(read_text: ReadText = _read_text) -> list[CgroupLimit]:
    """The memory limits that apply to this process: its cgroup and every parent, v2 and v1.

    Empty without cgroups, without limits, or when the files cannot be read.
    """
    own = _own_cgroups(read_text("/proc/self/cgroup"))
    if not own:
        return []
    mounts = _cgroup_mounts(read_text("/proc/self/mountinfo"))
    limits: list[CgroupLimit] = []
    seen: set[str] = set()
    for version, cgroup_path in own.items():
        if version == 2:
            limit_name, usage_name = "memory.max", "memory.current"
        else:
            limit_name, usage_name = "memory.limit_in_bytes", "memory.usage_in_bytes"
        for mount in mounts:
            if mount.version != version:
                continue
            for directory in _cgroup_directories(cgroup_path, mount):
                if directory in seen:
                    continue
                seen.add(directory)
                limit = _parse_limit(read_text(f"{directory}/{limit_name}"))
                if version == 2:
                    # Above memory.high the group is throttled and reclaimed: a limit in practice.
                    high = _parse_limit(read_text(f"{directory}/memory.high"))
                    if high is not None:
                        limit = high if limit is None else min(limit, high)
                if limit is None:
                    continue
                usage = _parse_count(read_text(f"{directory}/{usage_name}"))
                available = None
                if usage is not None:
                    stat = _parse_stat(read_text(f"{directory}/memory.stat"))
                    # File cache is charged to the cgroup but is given up under pressure.
                    # v1 counts the cgroup and its children in the "total_" fields.
                    prefix = "total_" if version == 1 and "total_inactive_file" in stat else ""
                    cache = stat.get(f"{prefix}inactive_file", 0) + stat.get(f"{prefix}active_file", 0)
                    available = max(0, limit - max(0, usage - cache))
                limits.append(CgroupLimit(limit, available, directory))
    return limits


def _windows_memory() -> Optional[tuple[int, int]]:
    """``(physical, available)`` bytes from ``GlobalMemoryStatusEx``, or None."""
    try:
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return None
        return int(status.ullTotalPhys), int(status.ullAvailPhys)
    except Exception:
        return None


def _psutil_memory() -> Optional[tuple[int, int]]:
    """``(physical, available)`` bytes from psutil, or None when it is not installed."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        return int(memory.total), int(memory.available)
    except Exception:
        return None


def _sysconf_physical() -> Optional[int]:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return int(pages) * int(page_size)


def _fallback_memory() -> tuple[Optional[int], Optional[int]]:
    """``(physical, available)`` on a platform without ``/proc/meminfo``; either can be None."""
    if sys.platform == "win32":
        found = _windows_memory()
        if found is not None:
            return found
    found = _psutil_memory()
    if found is not None:
        return found
    return _sysconf_physical(), None


def _address_space() -> Optional[tuple[int, Optional[int]]]:
    """``(limit, used)`` bytes of address space when the process has an ``RLIMIT_AS``, else None.

    ``used`` is None when the size of the process cannot be read.
    """
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_AS)
        unlimited = resource.RLIM_INFINITY
    except Exception:
        return None
    if soft == unlimited or soft <= 0 or soft >= _UNLIMITED_BYTES:
        return None
    used = None
    statm = _read_text("/proc/self/statm")
    if statm:
        try:
            used = int(statm.split()[0]) * int(os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, IndexError, OSError, ValueError):
            used = None
    return int(soft), used


class MemoryState(NamedTuple):
    """What the budget is computed from, in bytes. None: unknown."""

    #: Physical memory of the machine.
    physical: Optional[int]
    #: The smallest of the physical memory, the cgroup limits and the address-space limit.
    limit: Optional[int]
    #: Memory that can be taken now without swapping, within those limits.
    available: Optional[int]
    #: The smallest cgroup limit, if there is one.
    cgroup_limit: Optional[int]
    #: ``RLIMIT_AS`` of the process, if it has one.
    address_space_limit: Optional[int] = None


def memory_state(
    read_text: ReadText = _read_text,
    fallback: Callable[[], tuple[Optional[int], Optional[int]]] = _fallback_memory,
    address_space: Callable[[], Optional[tuple[int, Optional[int]]]] = _address_space,
) -> MemoryState:
    """Memory limit and available memory of this process."""
    meminfo = _parse_meminfo(read_text("/proc/meminfo"))
    physical: Optional[int] = meminfo.get("MemTotal")
    available: Optional[int] = meminfo.get("MemAvailable")
    if physical is None:
        physical, available = fallback()
    elif available is None:
        # Kernels before 3.14 have no MemAvailable.
        if "MemFree" in meminfo:
            available = meminfo["MemFree"] + meminfo.get("Cached", 0) + meminfo.get("Buffers", 0)

    limits = cgroup_memory_limits(read_text)
    cgroup_limit = min((entry.limit for entry in limits), default=None)
    limit = physical
    if cgroup_limit is not None:
        limit = cgroup_limit if limit is None else min(limit, cgroup_limit)
    for entry in limits:
        if entry.available is not None:
            available = entry.available if available is None else min(available, entry.available)

    address_space_limit = None
    rlimit = address_space()
    if rlimit is not None:
        address_space_limit, used = rlimit
        limit = address_space_limit if limit is None else min(limit, address_space_limit)
        if used is not None:
            left = max(0, address_space_limit - used)
            available = left if available is None else min(available, left)
    return MemoryState(physical=physical, limit=limit, available=available, cgroup_limit=cgroup_limit,
                       address_space_limit=address_space_limit)


def default_resident_budget_bytes(state: Optional[MemoryState] = None) -> int:
    """The default budget: ``min(0.25 * limit, 0.5 * available)``, in bytes.

    Without a known limit it is 0. Without a known available memory it is a
    quarter of the limit.
    """
    if state is None:
        state = memory_state()
    if state.limit is None or state.limit <= 0:
        return 0
    budget = RESIDENT_LIMIT_FRACTION * state.limit
    if state.available is not None:
        budget = min(budget, RESIDENT_AVAILABLE_FRACTION * max(0, state.available))
    return int(budget)


def normalize_resident(resident: Any, *, name: str = "resident") -> Union[bool, str]:
    """``False``, ``True`` or ``"auto"``; anything else raises ``ValueError``."""
    if isinstance(resident, (bool, np.bool_)):
        return bool(resident)
    if isinstance(resident, str) and resident.strip().lower() == "auto":
        return "auto"
    raise ValueError(f"`{name}` must be True, False or 'auto', got {resident!r}")


def _normalize_budget_bytes(resident_budget_bytes: Any, *, name: str) -> Optional[int]:
    if resident_budget_bytes is None:
        return None
    if isinstance(resident_budget_bytes, (bool, np.bool_)) or not isinstance(resident_budget_bytes, numbers.Integral):
        raise ValueError(f"`{name}` must be a non-negative integer number of bytes or None, got {resident_budget_bytes!r}")
    value = int(resident_budget_bytes)
    if value < 0:
        raise ValueError(f"`{name}` must be >= 0, got {value}")
    return min(value, RESIDENT_KEEP_ALWAYS)


def check_resident_arguments(resident: Any, resident_budget_bytes: Any = None) -> None:
    """Raise ``ValueError`` for arguments that :func:`resolve_resident_budget` rejects; read nothing."""
    normalize_resident(resident)
    _normalize_budget_bytes(resident_budget_bytes, name="resident_budget_bytes")


def resolve_resident_budget(
    resident: Any = "auto",
    resident_budget_bytes: Optional[int] = None,
    *,
    state: Optional[MemoryState] = None,
) -> int:
    """Bytes of decoded blocks an operator may keep, for ``_core.create_backed_operator``.

    Parameters
    ----------
    resident
        ``False``: 0, nothing is kept. ``True``: the matrix is kept whatever
        its size (the largest value). ``"auto"``: ``resident_budget_bytes`` if
        given, else :func:`default_resident_budget_bytes`.
    resident_budget_bytes
        An explicit budget for ``"auto"``, taken as given: it is not limited by
        the memory of the machine. Ignored for ``True`` and ``False``.
    state
        The memory state to use instead of reading it (tests).

    Raises
    ------
    ValueError
        For a ``resident`` other than ``True``, ``False`` and ``"auto"``, and
        for a budget that is not a non-negative integer.
    """
    mode = normalize_resident(resident)
    explicit = _normalize_budget_bytes(resident_budget_bytes, name="resident_budget_bytes")
    if mode is False:
        return 0
    if mode is True:
        return RESIDENT_KEEP_ALWAYS
    if explicit is not None:
        return explicit
    return default_resident_budget_bytes(state)


def format_bytes(n_bytes: int) -> str:
    """A byte count for messages: ``"812 MiB"``, ``"5.8 GiB"``."""
    value = float(n_bytes)
    for unit in ("bytes", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "bytes":
                return f"{int(value)} bytes"
            return f"{value:.0f} {unit}" if value >= 100.0 else f"{value:.1f} {unit}"
        value /= 1024.0
    raise AssertionError("unreachable")


__all__ = [
    "CgroupLimit",
    "MemoryState",
    "RESIDENT_AVAILABLE_FRACTION",
    "RESIDENT_KEEP_ALWAYS",
    "RESIDENT_LIMIT_FRACTION",
    "cgroup_memory_limits",
    "check_resident_arguments",
    "default_resident_budget_bytes",
    "format_bytes",
    "memory_state",
    "normalize_resident",
    "resolve_resident_budget",
]
