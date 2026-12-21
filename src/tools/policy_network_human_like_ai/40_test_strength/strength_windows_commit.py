"""Windows commit admission and telemetry for the separate XOT extension."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from functools import lru_cache
import os
import time

import psutil

from strength_engine import AvailableMemoryLimitError, ProcessManager
from strength_reporting import PerformanceMonitor
from strength_resources import AdaptiveEnginePools
from strength_tournament import atomic_write_json


MINIMUM_COMMIT_MIB = 12 * 1024


class PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        *[(key, ctypes.c_size_t) for key in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
            "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize",
        )],
        ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD),
    ]


@lru_cache(maxsize=1)
def performance_info_function():
    get_info = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    get_info.argtypes = [ctypes.POINTER(PerformanceInformation), wintypes.DWORD]
    get_info.restype = wintypes.BOOL
    return get_info


def commit_snapshot():
    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if not performance_info_function()(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    mib_per_page = info.PageSize / 1024**2
    return {
        "committed_mib": info.CommitTotal * mib_per_page,
        "commit_limit_mib": info.CommitLimit * mib_per_page,
        "commit_available_mib": (info.CommitLimit - info.CommitTotal) * mib_per_page,
        "commit_peak_mib": info.CommitPeak * mib_per_page,
    }


def startup_commit_check(args):
    projected = (2 * args.estimated_policy_server_memory_mib
                 + 4 * (args.estimated_engine_memory_mib + args.estimated_wrapper_memory_mib)
                 + args.engine_thread_budget * args.estimated_search_thread_memory_mib)
    snapshot = commit_snapshot()
    available = snapshot["commit_available_mib"]
    required = MINIMUM_COMMIT_MIB + projected
    if available < required:
        raise MemoryError(f"Windows commit headroom is {available:.0f} MiB; "
                          f"at least {required:.0f} MiB is required to start")
    print(f"startup_commit_available_mib {available:.0f}; minimum_commit_available_mib {MINIMUM_COMMIT_MIB}", flush=True)
    return snapshot


class CommitAwarePools(AdaptiveEnginePools):
    def can_admit(self):
        if not super().can_admit():
            return False

        def fits():
            _, unstarted = self._process_memory()
            projected = unstarted + self.thread_budget.total * self.thread_memory_mib
            return commit_snapshot()["commit_available_mib"] >= MINIMUM_COMMIT_MIB + projected

        if fits():
            return True
        for pool in self.pools:
            pool.close_idle()
        if fits():
            return True
        self.growth_blocked = True
        return False


class CommitProcessManager(ProcessManager):
    def spawn(self, command, env=None, stderr=None):
        available = commit_snapshot()["commit_available_mib"]
        if available < MINIMUM_COMMIT_MIB:
            self.low_memory_event.set()
            raise AvailableMemoryLimitError(
                f"Windows commit available {available:.0f} MiB is below {MINIMUM_COMMIT_MIB} MiB"
            )
        return super().spawn(command, env, stderr)


class CommitPerformanceMonitor(PerformanceMonitor):
    def _loop(self):
        psutil.cpu_percent(interval=None)
        i = 0
        gpu = (None, None)
        commit_reported = False
        write_failed = False
        while not self.stop_event.wait(self.interval_sec):
            try:
                commit = commit_snapshot()
            except OSError as error:
                print(f"commit telemetry failed; draining admitted games: {error}", flush=True)
                self.manager.low_memory_event.set()
                return
            ram = psutil.virtual_memory()
            if commit["commit_available_mib"] < MINIMUM_COMMIT_MIB:
                if not commit_reported:
                    print(f"Windows commit reserve reached ({commit['commit_available_mib']:.0f} MiB); "
                          "draining admitted games.", flush=True)
                commit_reported = True
                self.manager.low_memory_event.set()
            if ram.available / 1024**2 < self.manager.minimum_available_memory_mib:
                self.manager.low_memory_event.set()
            if i % max(1, round(5 / self.interval_sec)) == 0:
                gpu = self._gpu_sample()
            try:
                children = len(psutil.Process(os.getpid()).children(recursive=True))
            except psutil.Error:
                children = 0
            now = time.time()
            sample = dict(run_id=self.run_id, sampled_at_unix_sec=now, elapsed_sec=now - self.started_at,
                          cpu_percent=psutil.cpu_percent(interval=None), system_memory_used_mib=ram.used / 1024**2,
                          available_memory_mib=ram.available / 1024**2, system_memory_percent=ram.percent,
                          gpu_percent=gpu[0], gpu_memory_used_mib=gpu[1], child_processes=children,
                          configured_minimum_available_memory_mib=self.manager.minimum_available_memory_mib,
                          **commit)
            self.samples.append(sample)
            try:
                atomic_write_json(self.output_dir / "performance_live.json",
                                  {**sample, "low_memory_limit_reached": self.manager.low_memory_event.is_set(),
                                   "minimum_commit_available_mib": MINIMUM_COMMIT_MIB})
            except PermissionError as error:
                # A Windows reader can briefly prevent os.replace. Keep sampling and guarding.
                if not write_failed:
                    print(f"performance_live.json busy; retrying on the next sample: {error}", flush=True)
                write_failed = True
            else:
                write_failed = False
            i += 1

    @staticmethod
    def _sample_fields():
        return [*PerformanceMonitor._sample_fields(), "committed_mib", "commit_limit_mib",
                "commit_available_mib", "commit_peak_mib"]

    @classmethod
    def _summary(cls, samples, **kwargs):
        return {**super()._summary(samples, **kwargs),
                "minimum_commit_available_mib": cls._aggregate(samples, "commit_available_mib", min),
                "maximum_committed_mib": cls._aggregate(samples, "committed_mib", max),
                "configured_minimum_commit_available_mib": MINIMUM_COMMIT_MIB}


@contextmanager
def guard_expanded_tournament(battle):
    """Use the extension's budget without changing the reference implementation."""
    pools, monitor, manager = battle.AdaptiveEnginePools, battle.PerformanceMonitor, battle.ProcessManager
    battle.AdaptiveEnginePools = CommitAwarePools
    battle.PerformanceMonitor = CommitPerformanceMonitor
    battle.ProcessManager = CommitProcessManager
    try:
        yield
    finally:
        battle.AdaptiveEnginePools = pools
        battle.PerformanceMonitor = monitor
        battle.ProcessManager = manager
