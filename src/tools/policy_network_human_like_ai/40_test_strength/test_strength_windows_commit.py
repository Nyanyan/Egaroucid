import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import strength_windows_commit as guard


class WindowsCommitTests(unittest.TestCase):
    def test_admission_accounts_for_unstarted_processes_and_search_threads(self):
        pool = guard.CommitAwarePools.__new__(guard.CommitAwarePools)
        pool._process_memory = Mock(return_value=(8500, 2600))
        pool.thread_budget = SimpleNamespace(total=70)
        pool.thread_memory_mib = 64
        pool.pools = [Mock()]
        with patch.object(guard.AdaptiveEnginePools, "can_admit", return_value=True):
            needed = guard.MINIMUM_COMMIT_MIB + 2600 + 70 * 64
            with patch.object(guard, "commit_snapshot", return_value={"commit_available_mib": needed - 1}):
                self.assertFalse(pool.can_admit())
                pool.pools[0].close_idle.assert_called_once()
            with patch.object(guard, "commit_snapshot", return_value={"commit_available_mib": needed}):
                self.assertTrue(pool.can_admit())

    def test_spawn_stops_when_commit_is_below_the_reserve(self):
        manager = guard.CommitProcessManager(12_288)
        with patch.object(guard, "commit_snapshot", return_value={"commit_available_mib": 8_000}), \
                patch.object(guard.ProcessManager, "spawn") as spawn:
            with self.assertRaises(guard.AvailableMemoryLimitError):
                manager.spawn(["unused"])
            spawn.assert_not_called()
        self.assertTrue(manager.low_memory_event.is_set())

    def test_busy_telemetry_file_does_not_end_sampling(self):
        manager = guard.CommitProcessManager(12_288)
        with tempfile.TemporaryDirectory() as folder:
            monitor = guard.CommitPerformanceMonitor(Path(folder), 2, manager, "fixture")
            monitor.stop_event.wait = Mock(side_effect=[False, False, True])
            ram = SimpleNamespace(available=40 * 1024**3, used=15 * 1024**3, percent=20)
            commit = {"commit_available_mib": 15_000, "commit_limit_mib": 50_000,
                      "committed_mib": 35_000, "commit_peak_mib": 37_000}
            with patch.object(guard.psutil, "virtual_memory", return_value=ram), \
                    patch.object(monitor, "_gpu_sample", return_value=(0, 0)), \
                    patch.object(guard, "commit_snapshot", return_value=commit), \
                    patch.object(guard, "atomic_write_json", side_effect=[PermissionError("busy"), None]) as write:
                monitor._loop()
            self.assertEqual(len(monitor.samples), 2)
            self.assertEqual(write.call_args.args[1]["commit_available_mib"], 15_000)
            self.assertFalse(manager.low_memory_event.is_set())


if __name__ == "__main__":
    unittest.main()
