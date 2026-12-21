"""Check NO_BOOK builds with the C API example and optional console executable.

Build with -DNO_BOOK=ON -DBUILD_ENGINE_LIB=ON, including egaroucid_cpp_example.
Pass the sample executable as the first argument. For --console, keep the usual
evaluation files next to the executable in resources/.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[3]
RESOURCES = ROOT / "bin/resources"


def check_example(executable, cwd):
    # The shipped example requests use_book=1 in the initial position.
    result = subprocess.run([executable], cwd=cwd, capture_output=True, text=True,
                            check=True, timeout=30)
    assert re.search(r"best move=(c4|d3|e6|f5) .* depth=[1-9]\d* nodes=[1-9]\d*", result.stdout), result
    assert "n_legal=4" in result.stdout and "n_flipped=1" in result.stdout, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    parser.add_argument("--console", type=Path)
    args = parser.parse_args()
    example = args.example.resolve()
    book = RESOURCES / "book.egbk3"
    assert book.is_file(), "This check needs the repository's opening book"
    check_example(example, ROOT)
    with tempfile.TemporaryDirectory() as directory:
        resources = Path(directory) / "bin/resources"
        resources.mkdir(parents=True)
        for name in ("eval.egev2", "eval_move_ordering_end.egev", "offset0_16.egev2", "decay_half16.egev2"):
            shutil.copyfile(RESOURCES / name, resources / name)
        shutil.copytree(RESOURCES / "hash", resources / "hash")
        check_example(example, directory)
        assert not (resources / book.name).exists()
        if hasattr(os, "mkfifo"):
            # A reader opening this pipe would block even if it discarded the book.
            os.mkfifo(resources / book.name)
            check_example(example, directory)
    print("PASS: C API searches with and without a book file")

    if args.console:
        # setboard triggers the contest root table and per-opening file lookups.
        start = "-" * 27 + "WB------BW" + "-" * 27 + " B"
        result = subprocess.run(
            [args.console.resolve(), "-quiet", "-noise", "-l", "3", "-t", "1", "-book", book,
             "-contestbook", RESOURCES / "cbook"],
            input=f"setboard {start}\nhint 2\nplay f5d6\nanalyze\ninit\ngo\nexit\n", capture_output=True,
            text=True, check=True, timeout=30)
        assert not re.search(r"importing .*egbk|book found|level Book|contest book|contest root table", result.stderr), result
        assert "Book" not in result.stdout and "level 3 depth 3@" in result.stderr, result
        hints, separator, _ = result.stdout.partition("Alternative")
        assert separator and hints.count("3@100%") == 2, result
        print("PASS: console ignores opening and contest books for hints, analysis and search")


if __name__ == "__main__":
    main()
