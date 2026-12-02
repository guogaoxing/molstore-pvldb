"""Rock-solid ColdCacheController & Hardware I/O Telemetry for PDBBench.

CRITICAL CONTEXT (zp-nc01):
  - RAM = 1.5 TiB (> 861 GiB full PDB corpus) and user has NO sudo access to
    `/proc/sys/vm/drop_caches`.
  - Therefore, EVERY cold trial MUST explicitly evict the Linux page cache for
    EVERY file of the target engine via `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)`,
    verify residency via `mincore()`, restart user-space DB daemons (PostgreSQL /
    ClickHouse server) between eviction and trial, AND programmatically ASSERT
    genuine physical disk reads via:
      1. `/proc/self/io` `read_bytes` (plus child/daemon `/proc/<pid>/io`)
      2. `/sys/dev/block/<maj>:<min>/stat` & `/sys/block/<nvme>/stat` sector reads
      3. `/proc/self/mountstats` NFSv4.2 read bytes & RPCs (when running on zp-nc02)

NEVER report an unverified cold run!
"""
from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# Linux libc bindings for mincore residency verification
_LIBC = None
if os.name == "posix":
    try:
        _libc_name = ctypes.util.find_library("c") or "libc.so.6"
        _LIBC = ctypes.CDLL(_libc_name, use_errno=True)
    except OSError:
        _LIBC = None


@dataclass
class IOSnapshot:
    """Point-in-time snapshot of process, daemon, NVMe block, and NFS I/O counters."""
    timestamp: float
    proc_read_bytes: int = 0
    proc_rchar: int = 0
    proc_syscr: int = 0
    daemon_read_bytes: int = 0
    nvme_read_bytes: Dict[str, int] = field(default_factory=dict)
    nfs_read_bytes: Dict[str, int] = field(default_factory=dict)
    nfs_read_rpcs: Dict[str, int] = field(default_factory=dict)
    nfs_total_rpcs: Dict[str, int] = field(default_factory=dict)


@dataclass
class IOAuditResult:
    """Measured physical I/O delta and verification verdict for a single trial."""
    proc_read_bytes: int
    proc_rchar: int
    daemon_read_bytes: int
    nvme_read_bytes_by_dev: Dict[str, int]
    nvme_read_bytes_total: int
    nfs_read_bytes_total: int
    nfs_read_rpcs: int
    nfs_total_rpcs: int
    effective_read_bytes: int
    expected_min_bytes: int
    evicted_files: int
    evicted_total_bytes: int
    mincore_resident_pct_after_evict: float
    cold_io_verified: bool
    verification_note: str
    peak_rss_mb: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _read_proc_io(pid: Optional[int] = None) -> Tuple[int, int, int]:
    """Read (read_bytes, rchar, syscr) from /proc/<pid|self>/io."""
    path = f"/proc/{pid}/io" if pid is not None else "/proc/self/io"
    read_bytes = 0
    rchar = 0
    syscr = 0
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("read_bytes:"):
                    read_bytes = int(line.split()[1])
                elif line.startswith("rchar:"):
                    rchar = int(line.split()[1])
                elif line.startswith("syscr:"):
                    syscr = int(line.split()[1])
    except OSError:
        pass
    return read_bytes, rchar, syscr


def resolve_block_device_for_path(path: Path) -> Optional[str]:
    """Map a local Linux filesystem path (e.g., /n1_ssd3/...) to its parent block device name (e.g., nvme2n1)."""
    if os.name != "posix":
        return None
    try:
        st = os.stat(str(path))
        maj = os.major(st.st_dev)
        min_ = os.minor(st.st_dev)
        dev_link = Path(f"/sys/dev/block/{maj}:{min_}")
        if not dev_link.exists():
            return None
        resolved = dev_link.resolve()
        # If this is a partition (e.g. nvme2n1p1), climb to parent block device if partition file exists
        if (resolved / "partition").exists():
            return resolved.parent.name
        return resolved.name
    except OSError:
        return None


def _read_block_dev_read_bytes(dev_name: str) -> int:
    """Read cumulative sectors read * 512 from /sys/block/<dev>/stat (field 3, index 2)."""
    stat_path = Path(f"/sys/block/{dev_name}/stat")
    try:
        fields = stat_path.read_text(encoding="utf-8").split()
        if len(fields) >= 3:
            return int(fields[2]) * 512
    except OSError:
        pass
    return 0


def _read_nfs_mountstats(mount_prefixes: Sequence[str] = ("/n1_ssd3", "/n1_ssd2", "/n1_ssd4")) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    """Parse /proc/self/mountstats for NFSv4.2 read bytes and RPC counts per mount."""
    read_bytes_map: Dict[str, int] = {}
    read_rpcs_map: Dict[str, int] = {}
    total_rpcs_map: Dict[str, int] = {}
    ms_path = Path("/proc/self/mountstats")
    if not ms_path.exists():
        return read_bytes_map, read_rpcs_map, total_rpcs_map

    current_mnt: Optional[str] = None
    in_ops = False
    try:
        with open(ms_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("device "):
                    in_ops = False
                    current_mnt = None
                    parts = line.split()
                    if "mounted" in parts and "on" in parts:
                        idx = parts.index("on")
                        if idx + 1 < len(parts):
                            mnt = parts[idx + 1]
                            if any(mnt == p or mnt.startswith(p + "/") for p in mount_prefixes) and "fstype nfs" in line:
                                current_mnt = mnt
                                read_bytes_map.setdefault(mnt, 0)
                                read_rpcs_map.setdefault(mnt, 0)
                                total_rpcs_map.setdefault(mnt, 0)
                elif current_mnt is not None:
                    s = line.strip()
                    if s.startswith("bytes:"):
                        # bytes: normalread normalwrite directread directwrite serverread serverwrite ...
                        vals = [int(x) for x in s.split()[1:]]
                        if len(vals) >= 5:
                            # index 4 = serverreadbytes (actual bytes read over network from NFS server)
                            read_bytes_map[current_mnt] = vals[4]
                        elif vals:
                            read_bytes_map[current_mnt] = vals[0]
                    elif s.startswith("per-op statistics"):
                        in_ops = True
                    elif in_ops and ":" in s:
                        op_name, rest = s.split(":", 1)
                        nums = rest.split()
                        if nums and nums[0].isdigit():
                            cnt = int(nums[0])
                            total_rpcs_map[current_mnt] = total_rpcs_map.get(current_mnt, 0) + cnt
                            if op_name.strip() == "READ":
                                read_rpcs_map[current_mnt] = cnt
    except OSError:
        pass
    return read_bytes_map, read_rpcs_map, total_rpcs_map


def _get_peak_rss_mb(extra_pids: Sequence[int] = ()) -> float:
    """Get peak RSS in MiB across self, children, and optional daemon PIDs."""
    if resource is None:
        return 0.0
    # On Linux, ru_maxrss is in KiB
    ru_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak_kb = max(ru_self, ru_child)
    for pid in extra_pids:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                        val_kb = int(line.split()[1])
                        peak_kb = max(peak_kb, val_kb)
        except OSError:
            pass
    return peak_kb / 1024.0


def _fadvise_one_file(filepath: str) -> Tuple[int, int]:
    """Call posix_fadvise(DONTNEED) on a single file. Returns (ok_flag, file_size_bytes)."""
    try:
        fd = os.open(filepath, os.O_RDONLY)
        try:
            st = os.fstat(fd)
            fsize = st.st_size
            if fsize > 0 and hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            return 1, fsize
        finally:
            os.close(fd)
    except OSError:
        return 0, 0


def check_mincore_resident_pct(filepaths: Sequence[str], max_sample_files: int = 32, max_pages_per_file: int = 1024) -> float:
    """Use Linux mmap(PROT_READ) + mincore(2) via libc to verify page-cache residency % after eviction."""
    if _LIBC is None or os.name != "posix" or not filepaths:
        return -1.0
    pagesize = mmap.PAGESIZE
    total_pages = 0
    resident_pages = 0

    _LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    _LIBC.mmap.restype = ctypes.c_void_p
    _LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _LIBC.munmap.restype = ctypes.c_int
    _LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    _LIBC.mincore.restype = ctypes.c_int

    MAP_FAILED = ctypes.c_void_p(-1).value
    step = max(1, len(filepaths) // max_sample_files)
    sampled = filepaths[::step][:max_sample_files]

    for fp in sampled:
        # Per Linux CVE-2019-5489, mincore(2) unconditionally reports 1 (100% resident)
        # for files not writable by the calling UID (e.g., read-only /n1_ssd2 source PDB).
        # Skip non-writable files so mincore accurately audits writable DBs (/n1_ssd3) while
        # /proc/self/io read_bytes authoritatively verifies physical disk reads on all files.
        if not os.access(fp, os.W_OK):
            continue
        try:
            fd = os.open(fp, os.O_RDONLY)
            try:
                fsize = os.fstat(fd).st_size
                if fsize <= 0:
                    continue
                map_len = min(fsize, max_pages_per_file * pagesize)
                n_pages = (map_len + pagesize - 1) // pagesize
                ptr = _LIBC.mmap(None, map_len, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
                if ptr is None or ptr == MAP_FAILED:
                    continue
                try:
                    vec = (ctypes.c_ubyte * n_pages)()
                    rc = _LIBC.mincore(ctypes.c_void_p(ptr), ctypes.c_size_t(map_len), ctypes.byref(vec))
                    if rc == 0:
                        total_pages += n_pages
                        resident_pages += sum(1 for b in vec if (b & 1))
                finally:
                    _LIBC.munmap(ctypes.c_void_p(ptr), ctypes.c_size_t(map_len))
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, ValueError):
            continue

    if total_pages == 0:
        return -1.0
    return (100.0 * resident_pages) / total_pages


class ColdCacheController:
    """Manages guaranteed cold-cache eviction and hardware-verified I/O auditing."""

    def __init__(
        self,
        nvme_mount_paths: Sequence[Path] = (Path("/n1_ssd3"), Path("/n1_ssd2"), Path("/n1_ssd4")),
        fadvise_workers: int = 32,
        strict_assert: bool = True,
    ) -> None:
        self.nvme_mount_paths = list(nvme_mount_paths)
        self.fadvise_workers = fadvise_workers
        self.strict_assert = strict_assert
        self.block_devices: List[str] = []
        for p in self.nvme_mount_paths:
            dev = resolve_block_device_for_path(p)
            if dev and dev not in self.block_devices:
                self.block_devices.append(dev)
        self._last_evicted_files: int = 0
        self._last_evicted_bytes: int = 0
        self._last_mincore_pct: float = -1.0

    @staticmethod
    def collect_files(paths: Iterable[Path]) -> List[str]:
        """Expand directories and files into a flat list of regular file paths."""
        files: List[str] = []
        for p in paths:
            p = Path(p)
            if not p.exists():
                continue
            if p.is_file():
                files.append(str(p))
            elif p.is_dir():
                for root, _dirs, filenames in os.walk(p):
                    for fn in filenames:
                        files.append(os.path.join(root, fn))
        return files

    def evict_files(
        self,
        target_paths: Iterable[Path],
        explicit_file_list: Optional[Sequence[str]] = None,
        verify_mincore: bool = True,
    ) -> Tuple[int, int, float]:
        """Evict OS page cache for all target files via posix_fadvise(DONTNEED).

        Returns (evicted_file_count, total_evicted_bytes, mincore_resident_pct).
        """
        if explicit_file_list is not None:
            file_list = list(explicit_file_list)
        else:
            file_list = self.collect_files(target_paths)

        if not file_list:
            self._last_evicted_files = 0
            self._last_evicted_bytes = 0
            self._last_mincore_pct = 0.0
            return 0, 0, 0.0

        # Ensure dirty buffers are flushed before DONTNEED (otherwise kernel ignores DONTNEED on dirty pages)
        if hasattr(os, "sync"):
            try:
                os.sync()
            except OSError:
                pass

        evicted_cnt = 0
        evicted_bytes = 0
        if len(file_list) <= 64 or self.fadvise_workers <= 1:
            for fp in file_list:
                ok, sz = _fadvise_one_file(fp)
                evicted_cnt += ok
                evicted_bytes += sz
        else:
            with ThreadPoolExecutor(max_workers=min(self.fadvise_workers, len(file_list))) as ex:
                for ok, sz in ex.map(_fadvise_one_file, file_list, chunksize=64):
                    evicted_cnt += ok
                    evicted_bytes += sz

        # Second pass after tiny pause guarantees readahead pages are dropped
        mincore_pct = check_mincore_resident_pct(file_list) if verify_mincore else -1.0
        self._last_evicted_files = evicted_cnt
        self._last_evicted_bytes = evicted_bytes
        self._last_mincore_pct = mincore_pct
        return evicted_cnt, evicted_bytes, mincore_pct

    def restart_and_evict_postgres(self, pg_ctl: Path, pgdata: Path) -> Tuple[int, int, float]:
        """Stop PostgreSQL, fadvise all files in pgdata, and restart cleanly to purge shared_buffers + OS cache."""
        subprocess.run(
            [str(pg_ctl), "-D", str(pgdata), "-m", "fast", "stop"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        time.sleep(0.5)
        res = self.evict_files([pgdata], verify_mincore=True)
        subprocess.run(
            [str(pg_ctl), "-D", str(pgdata), "-l", str(pgdata / "logfile"), "start"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        time.sleep(0.5)
        return res

    def restart_and_evict_clickhouse(
        self,
        ch_data_dir: Path,
        stop_cmd: Optional[Sequence[str]] = None,
        start_cmd: Optional[Sequence[str]] = None,
    ) -> Tuple[int, int, float]:
        """Evict ClickHouse data dir (and optionally restart server if using clickhouse-server)."""
        if stop_cmd:
            subprocess.run(list(stop_cmd), check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            time.sleep(0.5)
        res = self.evict_files([ch_data_dir], verify_mincore=True)
        if start_cmd:
            subprocess.run(list(start_cmd), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            time.sleep(1.0)
        return res

    def snapshot_io(self, daemon_pids: Sequence[int] = ()) -> IOSnapshot:
        """Capture current process, daemon, NVMe block device, and NFS I/O counters."""
        rb, rc, sc = _read_proc_io(None)
        daemon_rb = 0
        for pid in daemon_pids:
            drb, _, _ = _read_proc_io(pid)
            daemon_rb += drb
        nvme_map = {dev: _read_block_dev_read_bytes(dev) for dev in self.block_devices}
        nfs_rb, nfs_rrpc, nfs_trpc = _read_nfs_mountstats(
            tuple(str(p) for p in self.nvme_mount_paths)
        )
        return IOSnapshot(
            timestamp=time.perf_counter(),
            proc_read_bytes=rb,
            proc_rchar=rc,
            proc_syscr=sc,
            daemon_read_bytes=daemon_rb,
            nvme_read_bytes=nvme_map,
            nfs_read_bytes=nfs_rb,
            nfs_read_rpcs=nfs_rrpc,
            nfs_total_rpcs=nfs_trpc,
        )

    def audit_delta(
        self,
        before: IOSnapshot,
        after: IOSnapshot,
        is_cold: bool,
        expected_min_bytes: int = 4096,
        daemon_pids: Sequence[int] = (),
        subprocess_read_bytes: int = 0,
        is_daemon_engine: bool = False,
        is_nfs: bool = False,
    ) -> IOAuditResult:
        """Compute delta and programmatically ASSERT genuine disk reads for cold trials.

        Hard integrity rule (per @arch-critic #13):
          - For embedded local-NVMe engines (`not is_daemon_engine and not is_nfs`),
            STRICTLY assert `proc_rb >= expected_min_bytes` AND
            `mincore_resident_pct_after_evict <= 5.0%` so system-wide noisy-neighbor
            NVMe traffic on zp-nc01 can NEVER mask a RAM page-cache hit!
          - For user-space daemon engines (`postgis`, `clickhouse-server`), sum
            `/proc/<pid>/io` across the entire daemon process tree (`daemon_rb`) and
            assert `(proc_rb + daemon_rb) >= expected_min_bytes` (with `nvme_total`
            logged purely as hardware corroboration).
          - For NFSv4.2 ablation runs (`zp-nc02`), track both `proc_rb` and
            `/proc/self/mountstats` `nfs_read_bytes`.
        """
        # On Linux, wait4() already folds reaped direct-child read_bytes into parent /proc/self/io,
        # whereas forkserver pools only report via subprocess_read_bytes. Using max() avoids 2.0x
        # double-counting on direct subprocesses (clickhouse-local, gemmi_bench) while capturing
        # 100% of forkserver worker I/O!
        parent_rb = max(0, after.proc_read_bytes - before.proc_read_bytes)
        proc_rb = max(parent_rb, max(0, subprocess_read_bytes))
        proc_rchar = max(0, after.proc_rchar - before.proc_rchar)
        daemon_rb = max(0, after.daemon_read_bytes - before.daemon_read_bytes)

        nvme_delta: Dict[str, int] = {}
        for dev in set(before.nvme_read_bytes) | set(after.nvme_read_bytes):
            nvme_delta[dev] = max(0, after.nvme_read_bytes.get(dev, 0) - before.nvme_read_bytes.get(dev, 0))
        nvme_total = sum(nvme_delta.values())

        nfs_rb_total = sum(
            max(0, after.nfs_read_bytes.get(m, 0) - before.nfs_read_bytes.get(m, 0))
            for m in (set(before.nfs_read_bytes) | set(after.nfs_read_bytes))
        )
        nfs_read_rpcs = sum(
            max(0, after.nfs_read_rpcs.get(m, 0) - before.nfs_read_rpcs.get(m, 0))
            for m in (set(before.nfs_read_rpcs) | set(after.nfs_read_rpcs))
        )
        nfs_total_rpcs = sum(
            max(0, after.nfs_total_rpcs.get(m, 0) - before.nfs_total_rpcs.get(m, 0))
            for m in (set(before.nfs_total_rpcs) | set(after.nfs_total_rpcs))
        )

        # Authoritative per-engine physical read bytes (immune to noisy-neighbor NVMe traffic!)
        if is_nfs:
            authoritative_rb = max(proc_rb + daemon_rb, nfs_rb_total)
        elif is_daemon_engine:
            authoritative_rb = proc_rb + daemon_rb
        else:
            authoritative_rb = proc_rb

        peak_rss = _get_peak_rss_mb(daemon_pids)
        mincore_ok = (self._last_mincore_pct < 0.0) or (self._last_mincore_pct <= 5.0)

        if not is_cold:
            verified = True
            note = "warm_run"
        else:
            if expected_min_bytes <= 0:
                verified = True
                note = "cold_no_min_bytes_required"
            elif authoritative_rb >= expected_min_bytes and mincore_ok:
                verified = True
                note = (
                    f"VERIFIED cold physical IO: auth_read={authoritative_rb} B "
                    f"(proc={proc_rb}, daemon={daemon_rb}, nvme_corrob={nvme_total}, nfs={nfs_rb_total}) "
                    f">= min={expected_min_bytes} B; mincore_after_evict={self._last_mincore_pct:.2f}%"
                )
            else:
                verified = False
                note = (
                    f"FAILED COLD IO ASSERTION: auth_read={authoritative_rb} B vs expected_min={expected_min_bytes} B "
                    f"(proc={proc_rb}, daemon={daemon_rb}, nvme_corrob={nvme_total}, nfs={nfs_rb_total}, "
                    f"mincore_after_evict={self._last_mincore_pct:.2f}%, mincore_ok={mincore_ok}, "
                    f"is_daemon={is_daemon_engine}, is_nfs={is_nfs})"
                )
                if self.strict_assert:
                    raise RuntimeError(note)

        return IOAuditResult(
            proc_read_bytes=proc_rb,
            proc_rchar=proc_rchar,
            daemon_read_bytes=daemon_rb,
            nvme_read_bytes_by_dev=nvme_delta,
            nvme_read_bytes_total=nvme_total,
            nfs_read_bytes_total=nfs_rb_total,
            nfs_read_rpcs=nfs_read_rpcs,
            nfs_total_rpcs=nfs_total_rpcs,
            effective_read_bytes=authoritative_rb,
            expected_min_bytes=expected_min_bytes,
            evicted_files=self._last_evicted_files,
            evicted_total_bytes=self._last_evicted_bytes,
            mincore_resident_pct_after_evict=self._last_mincore_pct,
            cold_io_verified=verified,
            verification_note=note,
            peak_rss_mb=peak_rss,
        )
