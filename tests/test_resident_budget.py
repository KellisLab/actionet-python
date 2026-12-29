"""The memory budget of resident backed operators (``actionet.io._resident``).

The policy reads ``/proc`` and the cgroup files through one function, so every
case here runs on fake files: cgroup v2 and v1, nested groups, "max", missing
files, and platforms without ``/proc``. No real cgroup is needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from actionet.io import _resident as resident
from actionet.io._resident import MemoryState

GIB = 1 << 30
MIB = 1 << 20

MEMINFO = """MemTotal:       {total} kB
MemFree:        {free} kB
MemAvailable:   {available} kB
Buffers:          204800 kB
Cached:         10485760 kB
SwapTotal:             0 kB
"""


def meminfo(total_gib=64, available_gib=48, free_gib=20):
    return MEMINFO.format(total=total_gib * GIB // 1024, free=free_gib * GIB // 1024,
                          available=available_gib * GIB // 1024)


V2_MOUNT = "35 25 0:30 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:9 - cgroup2 cgroup2 rw,nsdelegate\n"
V1_MOUNTS = (
    "30 25 0:26 / /sys/fs/cgroup ro,nosuid,nodev,noexec shared:9 - tmpfs tmpfs ro,mode=755\n"
    "33 30 0:29 / /sys/fs/cgroup/cpu,cpuacct rw,nosuid,nodev,noexec,relatime shared:11 - cgroup cgroup rw,cpu,cpuacct\n"
    "38 30 0:34 / /sys/fs/cgroup/memory rw,nosuid,nodev,noexec,relatime shared:16 - cgroup cgroup rw,memory\n"
)
OTHER_MOUNTS = (
    "22 28 0:21 / /proc rw,nosuid,nodev,noexec,relatime shared:13 - proc proc rw\n"
    "28 1 259:1 / / rw,relatime shared:1 - ext4 /dev/root rw,discard\n"
)


def reader(files):
    """``read_text`` over a dict of fake files; a missing path is an unreadable file."""
    return lambda path: files.get(path)


def state_of(files, fallback=None):
    if fallback is None:
        def fallback():
            raise AssertionError("the fallback must not be used when /proc/meminfo is readable")
    return resident.memory_state(reader(files), fallback, lambda: None)


# ---------------------------------------------------------------------------
# Without cgroup limits
# ---------------------------------------------------------------------------


def test_linux_without_cgroup_files():
    state = state_of({"/proc/meminfo": meminfo(64, 48)})
    assert state == MemoryState(physical=64 * GIB, limit=64 * GIB, available=48 * GIB, cgroup_limit=None)
    # A quarter of the limit is below half of what is available.
    assert resident.default_resident_budget_bytes(state) == 16 * GIB


def test_half_of_the_available_memory_caps_the_budget():
    state = state_of({"/proc/meminfo": meminfo(64, 10)})
    assert resident.default_resident_budget_bytes(state) == 5 * GIB
    state = state_of({"/proc/meminfo": meminfo(64, 0, 0)})
    assert resident.default_resident_budget_bytes(state) == 0


def test_kernel_without_memavailable():
    text = "MemTotal: 1048576 kB\nMemFree: 102400 kB\nBuffers: 10240 kB\nCached: 204800 kB\n"
    state = state_of({"/proc/meminfo": text})
    assert state.physical == GIB and state.available == (102400 + 10240 + 204800) * 1024


def test_root_cgroup_v2_has_no_limit():
    files = {
        "/proc/meminfo": meminfo(),
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": OTHER_MOUNTS + V2_MOUNT,
        # The root group has no memory.max.
    }
    state = state_of(files)
    assert state.cgroup_limit is None and state.limit == 64 * GIB
    assert resident.cgroup_memory_limits(reader(files)) == []


# ---------------------------------------------------------------------------
# cgroup v2
# ---------------------------------------------------------------------------


def v2_files(path, levels, *, total_gib=64, available_gib=48, mount=V2_MOUNT):
    """Fake files of a v2 hierarchy: ``levels`` maps a cgroup path to (max, current, stat) texts."""
    files = {
        "/proc/meminfo": meminfo(total_gib, available_gib),
        "/proc/self/cgroup": f"0::{path}\n",
        "/proc/self/mountinfo": OTHER_MOUNTS + mount,
    }
    for group, (limit, current, stat) in levels.items():
        directory = "/sys/fs/cgroup" + group.rstrip("/")
        if limit is not None:
            files[f"{directory}/memory.max"] = f"{limit}\n"
        if current is not None:
            files[f"{directory}/memory.current"] = f"{current}\n"
        if stat is not None:
            files[f"{directory}/memory.stat"] = stat
    return files


def test_cgroup_v2_limit_of_the_own_group():
    files = v2_files("/job", {"/job": (8 * GIB, 1 * GIB, "anon 1000\nfile 0\ninactive_file 0\nactive_file 0\n")})
    state = state_of(files)
    assert state.physical == 64 * GIB and state.cgroup_limit == 8 * GIB and state.limit == 8 * GIB
    assert state.available == 7 * GIB
    # min(0.25 * 8, 0.5 * 7) GiB
    assert resident.default_resident_budget_bytes(state) == 2 * GIB


def test_cgroup_v2_limit_of_a_parent_counts():
    levels = {
        "/slurm": ("max", 30 * GIB, None),
        "/slurm/uid_1000": ("max", 30 * GIB, None),
        "/slurm/uid_1000/job_7": (16 * GIB, 6 * GIB, "inactive_file 0\nactive_file 0\n"),
        "/slurm/uid_1000/job_7/step_0": ("max", 6 * GIB, None),
        "/slurm/uid_1000/job_7/step_0/task_0": ("max", 6 * GIB, None),
    }
    files = v2_files("/slurm/uid_1000/job_7/step_0/task_0", levels)
    limits = resident.cgroup_memory_limits(reader(files))
    assert [(entry.limit, entry.available, entry.directory) for entry in limits] == [
        (16 * GIB, 10 * GIB, "/sys/fs/cgroup/slurm/uid_1000/job_7")]
    state = state_of(files)
    assert state.limit == 16 * GIB and state.available == 10 * GIB
    assert resident.default_resident_budget_bytes(state) == 4 * GIB


def test_nested_v2_limits_take_the_smallest():
    levels = {
        "/a": (32 * GIB, 20 * GIB, "inactive_file 0\nactive_file 0\n"),
        "/a/b": (8 * GIB, 1 * GIB, "inactive_file 0\nactive_file 0\n"),
        "/a/b/c": (12 * GIB, 1 * GIB, "inactive_file 0\nactive_file 0\n"),
    }
    state = state_of(v2_files("/a/b/c", levels))
    assert state.cgroup_limit == 8 * GIB and state.limit == 8 * GIB
    # The tightest remainder over the levels: 7 GiB in /a/b (12 GiB are left in /a, 11 in /a/b/c).
    assert state.available == 7 * GIB
    # A parent that is nearly full counts even when its limit is not the smallest.
    levels["/a"] = (32 * GIB, 31 * GIB, "inactive_file 0\nactive_file 0\n")
    state = state_of(v2_files("/a/b/c", levels))
    assert state.limit == 8 * GIB and state.available == 1 * GIB
    assert resident.default_resident_budget_bytes(state) == GIB // 2


def test_file_cache_of_the_group_is_not_counted_as_used():
    stat = "anon 1073741824\nfile 5368709120\ninactive_file 3221225472\nactive_file 2147483648\nshmem 0\n"
    files = v2_files("/job", {"/job": (8 * GIB, 6 * GIB, stat)})
    state = state_of(files)
    # 6 GiB are charged, 5 GiB of them are file cache: 7 GiB can be had.
    assert state.available == 7 * GIB
    # Without memory.stat the whole usage counts.
    files = v2_files("/job", {"/job": (8 * GIB, 6 * GIB, None)})
    assert state_of(files).available == 2 * GIB
    # A limit without a usage file: the limit holds, the remainder is unknown, and the
    # machine's MemAvailable decides.
    files = v2_files("/job", {"/job": (8 * GIB, None, None)}, available_gib=3)
    state = state_of(files)
    assert state.limit == 8 * GIB and state.available == 3 * GIB


def test_machine_memory_below_the_cgroup_limit():
    files = v2_files("/job", {"/job": (256 * GIB, 2 * GIB, None)}, total_gib=64, available_gib=40)
    state = state_of(files)
    assert state.cgroup_limit == 256 * GIB and state.limit == 64 * GIB and state.available == 40 * GIB
    assert resident.default_resident_budget_bytes(state) == 16 * GIB


def test_memory_high_counts_as_a_limit():
    files = v2_files("/job", {"/job": ("max", 2 * GIB, "inactive_file 0\nactive_file 0\n")})
    files["/sys/fs/cgroup/job/memory.high"] = f"{6 * GIB}\n"
    state = state_of(files)
    assert state.cgroup_limit == 6 * GIB and state.limit == 6 * GIB and state.available == 4 * GIB
    # The smaller of memory.max and memory.high.
    files["/sys/fs/cgroup/job/memory.max"] = f"{5 * GIB}\n"
    assert state_of(files).limit == 5 * GIB
    files["/sys/fs/cgroup/job/memory.max"] = f"{8 * GIB}\n"
    assert state_of(files).limit == 6 * GIB
    files["/sys/fs/cgroup/job/memory.high"] = "max\n"
    assert state_of(files).limit == 8 * GIB


@pytest.mark.parametrize("text", ["max", "max\n", "", "garbage", "-1", str(1 << 62), "9223372036854771712"])
def test_values_that_mean_no_limit(text):
    files = v2_files("/job", {"/job": (text, 1 * GIB, None)})
    state = state_of(files)
    assert state.cgroup_limit is None and state.limit == 64 * GIB and state.available == 48 * GIB


def test_missing_cgroup_files_leave_the_machine_limit():
    base = v2_files("/job", {"/job": (8 * GIB, 1 * GIB, None)})
    for missing in ("/proc/self/cgroup", "/proc/self/mountinfo", "/sys/fs/cgroup/job/memory.max"):
        files = dict(base)
        del files[missing]
        state = state_of(files)
        assert state.cgroup_limit is None and state.limit == 64 * GIB, missing
    # Malformed lines are skipped.
    files = dict(base)
    files["/proc/self/cgroup"] = "not a cgroup line\n"
    files["/proc/self/mountinfo"] = "short line\n" + OTHER_MOUNTS
    assert state_of(files).cgroup_limit is None


def test_mount_that_shows_a_subtree():
    """A container sees its own group at the mount point: the path below the mount root is used."""
    mount = "35 25 0:30 /docker/abc /sys/fs/cgroup rw,relatime - cgroup2 cgroup2 rw\n"
    files = {
        "/proc/meminfo": meminfo(),
        "/proc/self/cgroup": "0::/docker/abc/worker\n",
        "/proc/self/mountinfo": OTHER_MOUNTS + mount,
        "/sys/fs/cgroup/memory.max": f"{4 * GIB}\n",
        "/sys/fs/cgroup/memory.current": f"{1 * GIB}\n",
        "/sys/fs/cgroup/worker/memory.max": "max\n",
    }
    limits = resident.cgroup_memory_limits(reader(files))
    assert [(entry.limit, entry.directory) for entry in limits] == [(4 * GIB, "/sys/fs/cgroup")]
    # A cgroup namespace: the process sees "/" and the limit sits on the mount point.
    files["/proc/self/cgroup"] = "0::/\n"
    files["/proc/self/mountinfo"] = OTHER_MOUNTS + V2_MOUNT
    assert state_of(files).limit == 4 * GIB
    # A path outside the mount root cannot be mapped: only the mount point is looked at.
    files["/proc/self/cgroup"] = "0::/../other\n"
    assert state_of(files).limit == 4 * GIB
    files["/proc/self/cgroup"] = "0::/elsewhere/group\n"
    files["/proc/self/mountinfo"] = OTHER_MOUNTS + mount
    assert state_of(files).limit == 4 * GIB


def test_mount_point_with_an_escaped_space():
    mount = "35 25 0:30 / /sys/fs/my\\040cgroup rw - cgroup2 cgroup2 rw\n"
    files = {
        "/proc/meminfo": meminfo(),
        "/proc/self/cgroup": "0::/job\n",
        "/proc/self/mountinfo": mount,
        "/sys/fs/my cgroup/job/memory.max": f"{2 * GIB}\n",
    }
    assert state_of(files).limit == 2 * GIB


# ---------------------------------------------------------------------------
# cgroup v1
# ---------------------------------------------------------------------------

V1_CGROUP = "12:cpu,cpuacct:/slurm/uid_1000/job_7\n9:memory:/slurm/uid_1000/job_7/step_0\n1:name=systemd:/user.slice\n"
V1_UNLIMITED = "9223372036854771712\n"


def v1_files(levels, *, cgroup=V1_CGROUP, available_gib=48):
    files = {
        "/proc/meminfo": meminfo(64, available_gib),
        "/proc/self/cgroup": cgroup,
        "/proc/self/mountinfo": OTHER_MOUNTS + V1_MOUNTS,
    }
    for group, (limit, usage, stat) in levels.items():
        directory = "/sys/fs/cgroup/memory" + group.rstrip("/")
        if limit is not None:
            files[f"{directory}/memory.limit_in_bytes"] = limit if isinstance(limit, str) else f"{limit}\n"
        if usage is not None:
            files[f"{directory}/memory.usage_in_bytes"] = f"{usage}\n"
        if stat is not None:
            files[f"{directory}/memory.stat"] = stat
    return files


def test_cgroup_v1_limit_in_bytes():
    stat = "cache 100\ninactive_file 5\nactive_file 5\ntotal_inactive_file 1073741824\ntotal_active_file 1073741824\n"
    files = v1_files({"/slurm/uid_1000/job_7/step_0": (12 * GIB, 5 * GIB, stat)})
    state = state_of(files)
    assert state.cgroup_limit == 12 * GIB and state.limit == 12 * GIB
    # 5 GiB used, 2 GiB of them file cache of the group and its children.
    assert state.available == 9 * GIB
    assert resident.default_resident_budget_bytes(state) == 3 * GIB


def test_cgroup_v1_unlimited_group_under_a_limited_parent():
    levels = {
        "/": (V1_UNLIMITED, 40 * GIB, None),
        "/slurm": (V1_UNLIMITED, 30 * GIB, None),
        "/slurm/uid_1000": (V1_UNLIMITED, 30 * GIB, None),
        "/slurm/uid_1000/job_7": (20 * GIB, 4 * GIB, "inactive_file 0\nactive_file 0\n"),
        "/slurm/uid_1000/job_7/step_0": (V1_UNLIMITED, 4 * GIB, None),
    }
    state = state_of(v1_files(levels))
    assert state.cgroup_limit == 20 * GIB and state.limit == 20 * GIB and state.available == 16 * GIB
    assert resident.default_resident_budget_bytes(state) == 5 * GIB


def test_cgroup_v1_without_total_fields_uses_the_plain_ones():
    stat = "cache 100\ninactive_file 1073741824\nactive_file 0\n"
    state = state_of(v1_files({"/slurm/uid_1000/job_7/step_0": (8 * GIB, 3 * GIB, stat)}))
    assert state.available == 6 * GIB


def test_only_the_memory_controller_of_v1_is_read():
    # The cpu hierarchy has another path; a limit file there must not be used.
    files = v1_files({})
    files["/sys/fs/cgroup/cpu,cpuacct/slurm/uid_1000/job_7/memory.limit_in_bytes"] = f"{GIB}\n"
    assert state_of(files).cgroup_limit is None


def test_hybrid_hierarchy_takes_the_smaller_limit():
    files = v1_files({"/slurm/uid_1000/job_7/step_0": (12 * GIB, 2 * GIB, None)},
                     cgroup=V1_CGROUP + "0::/user.slice/session.scope\n")
    files["/proc/self/mountinfo"] += "40 30 0:36 / /sys/fs/cgroup/unified rw - cgroup2 cgroup2 rw\n"
    assert state_of(files).limit == 12 * GIB
    files["/sys/fs/cgroup/unified/user.slice/memory.max"] = f"{6 * GIB}\n"
    files["/sys/fs/cgroup/unified/user.slice/memory.current"] = f"{5 * GIB}\n"
    state = state_of(files)
    assert state.limit == 6 * GIB and state.available == 1 * GIB


# ---------------------------------------------------------------------------
# Platforms without /proc
# ---------------------------------------------------------------------------


def no_rlimit():
    return None


def test_fallback_with_physical_and_available_memory():
    state = resident.memory_state(reader({}), lambda: (16 * GIB, 6 * GIB), no_rlimit)
    assert state == MemoryState(physical=16 * GIB, limit=16 * GIB, available=6 * GIB, cgroup_limit=None)
    assert resident.default_resident_budget_bytes(state) == 3 * GIB


def test_fallback_without_available_memory_uses_a_quarter_of_the_limit():
    state = resident.memory_state(reader({}), lambda: (16 * GIB, None), no_rlimit)
    assert state.available is None
    assert resident.default_resident_budget_bytes(state) == 4 * GIB


def test_nothing_known_means_no_budget():
    state = resident.memory_state(reader({}), lambda: (None, None), no_rlimit)
    assert state == MemoryState(None, None, None, None)
    assert resident.default_resident_budget_bytes(state) == 0
    assert resident.resolve_resident_budget("auto", state=state) == 0
    # True and an explicit budget do not need to know the machine.
    assert resident.resolve_resident_budget(True, state=state) == resident.RESIDENT_KEEP_ALWAYS
    assert resident.resolve_resident_budget("auto", 123, state=state) == 123


def test_address_space_limit():
    """``ulimit -v``: the limit counts, and what is left of it bounds the available memory."""
    files = {"/proc/meminfo": meminfo(64, 48)}
    state = resident.memory_state(reader(files), None, lambda: (8 * GIB, 2 * GIB))
    assert state == MemoryState(physical=64 * GIB, limit=8 * GIB, available=6 * GIB, cgroup_limit=None,
                                address_space_limit=8 * GIB)
    assert resident.default_resident_budget_bytes(state) == 2 * GIB
    # The size of the process is unknown: the limit still holds.
    state = resident.memory_state(reader(files), None, lambda: (8 * GIB, None))
    assert state.limit == 8 * GIB and state.available == 48 * GIB
    # Nearly used up, and above the machine's memory.
    state = resident.memory_state(reader(files), None, lambda: (8 * GIB, 9 * GIB))
    assert state.available == 0 and resident.default_resident_budget_bytes(state) == 0
    state = resident.memory_state(reader(files), None, lambda: (512 * GIB, 1 * GIB))
    assert state.limit == 64 * GIB and state.available == 48 * GIB and state.address_space_limit == 512 * GIB
    # Together with a cgroup limit, and without any other information.
    files = v2_files("/job", {"/job": (16 * GIB, 1 * GIB, None)})
    state = resident.memory_state(reader(files), None, lambda: (12 * GIB, 2 * GIB))
    assert state.limit == 12 * GIB and state.cgroup_limit == 16 * GIB and state.available == 10 * GIB
    state = resident.memory_state(reader({}), lambda: (None, None), lambda: (4 * GIB, 1 * GIB))
    assert state.limit == 4 * GIB and state.available == 3 * GIB
    assert resident.default_resident_budget_bytes(state) == 1 * GIB


def test_address_space_of_this_process():
    found = resident._address_space()
    resource = pytest.importorskip("resource")
    soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    if soft == resource.RLIM_INFINITY:
        assert found is None
    else:
        assert found is not None and found[0] == soft


def test_fallback_order(monkeypatch):
    monkeypatch.setattr(resident.sys, "platform", "darwin")
    monkeypatch.setattr(resident, "_psutil_memory", lambda: (8 * GIB, 2 * GIB))
    assert resident._fallback_memory() == (8 * GIB, 2 * GIB)
    # Without psutil: the physical memory of os.sysconf, and no available memory.
    monkeypatch.setattr(resident, "_psutil_memory", lambda: None)
    monkeypatch.setattr(resident, "_sysconf_physical", lambda: 8 * GIB)
    assert resident._fallback_memory() == (8 * GIB, None)
    monkeypatch.setattr(resident, "_sysconf_physical", lambda: None)
    assert resident._fallback_memory() == (None, None)
    # Windows asks the system first.
    monkeypatch.setattr(resident.sys, "platform", "win32")
    monkeypatch.setattr(resident, "_windows_memory", lambda: (32 * GIB, 20 * GIB))
    assert resident._fallback_memory() == (32 * GIB, 20 * GIB)
    monkeypatch.setattr(resident, "_windows_memory", lambda: None)
    monkeypatch.setattr(resident, "_psutil_memory", lambda: (32 * GIB, 10 * GIB))
    assert resident._fallback_memory() == (32 * GIB, 10 * GIB)


def test_unreadable_files_are_none(tmp_path):
    assert resident._read_text(str(tmp_path / "missing")) is None
    assert resident._read_text(str(tmp_path)) is None  # a directory
    path = tmp_path / "value"
    path.write_text("42\n")
    assert resident._read_text(str(path)) == "42\n"


def test_this_machine():
    """The real readers return a consistent state, whatever the platform."""
    state = resident.memory_state()
    budget = resident.default_resident_budget_bytes(state)
    assert budget >= 0
    if state.limit is not None:
        assert state.limit > 0 and budget <= 0.25 * state.limit
        if state.physical is not None:
            assert state.limit <= state.physical
        if state.cgroup_limit is not None:
            assert state.limit <= state.cgroup_limit
        if state.address_space_limit is not None:
            assert state.limit <= state.address_space_limit
    if state.available is not None:
        assert budget <= 0.5 * state.available
    assert resident.default_resident_budget_bytes() >= 0
    assert all(entry.limit > 0 for entry in resident.cgroup_memory_limits())


# ---------------------------------------------------------------------------
# resident = False, "auto", True
# ---------------------------------------------------------------------------

STATE = MemoryState(physical=64 * GIB, limit=64 * GIB, available=48 * GIB, cgroup_limit=None)


def test_resolve_resident_budget():
    assert resident.resolve_resident_budget(False, state=STATE) == 0
    assert resident.resolve_resident_budget(True, state=STATE) == 2**64 - 1
    assert resident.resolve_resident_budget("auto", state=STATE) == 16 * GIB
    assert resident.resolve_resident_budget(" AUTO ", state=STATE) == 16 * GIB
    assert resident.resolve_resident_budget(np.bool_(True), state=STATE) == 2**64 - 1
    assert resident.resolve_resident_budget(np.bool_(False), state=STATE) == 0
    # An explicit budget is taken as given, above the machine's memory too.
    assert resident.resolve_resident_budget("auto", 1, state=STATE) == 1
    assert resident.resolve_resident_budget("auto", 0, state=STATE) == 0
    assert resident.resolve_resident_budget("auto", 1024 * GIB, state=STATE) == 1024 * GIB
    assert resident.resolve_resident_budget("auto", np.int64(5 * MIB), state=STATE) == 5 * MIB
    assert resident.resolve_resident_budget("auto", 2**70, state=STATE) == 2**64 - 1
    # It is ignored for True and False.
    assert resident.resolve_resident_budget(False, 5 * GIB, state=STATE) == 0
    assert resident.resolve_resident_budget(True, 5, state=STATE) == 2**64 - 1


@pytest.mark.parametrize("value", [None, 1, 0, "yes", "true", "", "automatic", 0.5, [True], object()])
def test_invalid_resident_values(value):
    with pytest.raises(ValueError, match="must be True, False or 'auto'"):
        resident.resolve_resident_budget(value, state=STATE)
    with pytest.raises(ValueError, match="`backed_resident` must be True, False or 'auto'"):
        resident.normalize_resident(value, name="backed_resident")
    with pytest.raises(ValueError):
        resident.check_resident_arguments(value)


@pytest.mark.parametrize("value", [-1, 1.5, "100", True, np.float64(3.0), [1]])
def test_invalid_budgets(value):
    for mode in (False, "auto", True):
        with pytest.raises(ValueError, match="resident_budget_bytes"):
            resident.resolve_resident_budget(mode, value, state=STATE)
    with pytest.raises(ValueError, match="resident_budget_bytes"):
        resident.check_resident_arguments("auto", value)


def test_normalize_resident():
    assert resident.normalize_resident(True) is True
    assert resident.normalize_resident(False) is False
    assert resident.normalize_resident("auto") == "auto"
    assert resident.normalize_resident("Auto") == "auto"
    resident.check_resident_arguments("auto", None)
    resident.check_resident_arguments(True, 10)


def test_format_bytes():
    assert resident.format_bytes(0) == "0 bytes"
    assert resident.format_bytes(1023) == "1023 bytes"
    assert resident.format_bytes(1536) == "1.5 KiB"
    assert resident.format_bytes(812 * MIB) == "812 MiB"
    assert resident.format_bytes(int(5.8 * GIB)) == "5.8 GiB"
    assert resident.format_bytes(2**64 - 1).endswith("TiB")
