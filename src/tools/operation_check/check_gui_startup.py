"""Repeat the Portable GUI startup check with fresh settings and a new process each time."""

from common import Case, parser_for, require, run_suite
from gui import LANGUAGES, fixture, native


def check_startup(ctx, language):
    fixture(ctx, language=language)
    report = native(ctx, "startup")
    require(report.get("language") == language, f"Expected startup in {language}")
    require((ctx.directory / "frame-Main_scene.png").is_file(), "Missing initial board capture")


def startup_cases(runs):
    cases = []
    for i in range(runs):
        language = LANGUAGES[i % len(LANGUAGES)]
        cases.append(Case(f"startup-{i + 1:03d}-{language}", "Load, render the initial board and exit",
                          lambda ctx, lang=language: check_startup(ctx, lang)))
    return cases


if __name__ == "__main__":
    parser = parser_for("gui", "Egaroucid.exe")
    parser.add_argument("--runs", type=int, default=20, help="Total launches, cycling through all four languages")
    runs = parser.parse_args().runs
    if runs < 1:
        parser.error("--runs must be positive")
    raise SystemExit(run_suite("gui", parser, startup_cases(runs)))
