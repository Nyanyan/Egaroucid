"""Check fixed-time searches against a built Console with its usual resources."""

import argparse
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()

    # Below 75 ms the old conservative check stopped after depth one.
    # The longer run can reach the depth 29-30 second-best probe on this XOT.
    for option, budget, threads in [("-mt", 60, 1), ("-movetime", 1800, 4)]:
        result = subprocess.run(
            [str(args.exe.resolve()), option, str(budget), "-t", str(threads),
             "-hash", "20", "-quiet", "-noise", "-nobook", "-m", "3"],
            input="play f5f6d3c5d6c7b5e3\ngo\nsetboard -O" + "X" * 62 + " X\ngo\nquit\n",
            capture_output=True, text=True, errors="replace", check=True, timeout=60,
        )
        times = re.findall(r" elapsed 000:00:(\d{2})\.(\d{3}) nodes ", result.stderr)
        assert len(times) == 2, result.stderr
        mid, end = [int(seconds) * 1000 + int(ms) for seconds, ms in times]
        assert mid >= budget - 2, (budget, mid, result.stderr)
        assert "trying early break" not in result.stderr, result.stderr
        assert "completely searched" in result.stderr, result.stderr
        move, exact_move = result.stdout.split()
        assert move in {"f2", "f3", "f4", "d7", "e7", "f7", "g7"}, move
        assert exact_move == "a1", exact_move
        if budget >= 1000:
            assert end < budget, (budget, end)
        print(f"PASS {option} {budget} ms, midgame {mid} ms, exact {end} ms")


if __name__ == "__main__":
    main()
