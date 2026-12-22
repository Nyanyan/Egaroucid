"""Black-box release checks for a built Egaroucid console application."""

import re
import struct

from book_fixture import representative
from common import Case, parser_for, require, run_suite
from reference_board import Board


LAST_MOVE_BOARD = "-W" + "B" * 62


def engine(ctx, commands="", extra=(), *, allow_errors=False, book=False):
    exe = ctx.application()
    options = ["-quiet", "-noboard", "-thread", "1", "-hash", "18", "-l", "1"]
    options += ["-book", exe.parent / "resources/book.egbk3"] if book else ["-nobook"]
    result = ctx.run([exe, *options, *extra], input=commands, cwd=ctx.directory)
    require(result.returncode == 0, f"Exit code {result.returncode}; see stderr log")
    # Release packages contain seeds for large hashes only. The engine explicitly
    # supports generating the small test hash; retain the warning in raw logs.
    result.stderr = result.stderr.replace("[ERROR] can't open hash18.eghs\n", "").replace(
        "[ERROR] can't get hash. you can ignore this error\n", "")
    if not allow_errors:
        require("[ERROR]" not in result.stderr + result.stdout, "Engine reported an error; see logs")
    return result


def metadata(ctx):
    require(re.search(r"Egaroucid.*\d+\.\d+", engine(ctx, extra=["-v"]).stdout), "Version missing")
    help_text = engine(ctx, extra=["-help"]).stdout
    require(all(option in help_text for option in ("-gtp", "-solve", "-thread", "-selfplay")), "CLI help incomplete")
    commands = engine(ctx, "help\nexit\n").stdout
    require(all(command in commands for command in ("chthread", "transcript", "setboard", "hint")), "Command help incomplete")


def argument_error(ctx):
    result = ctx.run([ctx.application(), "-thread"])
    require(result.returncode != 0 and "requires 1 argument" in result.stderr, "Missing argument was not rejected")


def settime(ctx):
    result = ctx.run([ctx.application(), "-mode", "3", "-time", "10", "-nobook", "-thread", "1", "-hash", "18"],
                     input="settime b -1\nsettime w 2a\nsettime b 18446744073709552\nsettime w 2 3\n"
                           "settimems b -5\nsettime b 0\nsettime w 7\nsettimems w 1250\nexit\n")
    require(result.returncode == 0 and result.stderr.count("[ERROR] invalid seconds") == 2 and
            "[ERROR] seconds out of range" in result.stderr and "[ERROR] invalid milliseconds" in result.stderr and
            "[ERROR] please input <color> <seconds>" in result.stderr, "Invalid clock input was not rejected")
    require(re.findall(r"BLACK Remaining (\S+)s", result.stdout) == ["10.00"] * 6 + ["0.00"] * 3 and
            re.findall(r"WHITE Remaining (\S+)s", result.stdout) == ["10.00"] * 7 + ["7.00", "1.25"],
            "A rejected clock change modified time or a valid change did not apply")


def perft(ctx):
    for mode in (1, 2):
        result = engine(ctx, extra=["-perft", "5", str(mode)])
        require(f"perft mode {mode} depth 5 1396 leaves" in result.stdout, "Incorrect depth-5 move tree")


def history(ctx):
    result = engine(ctx, "play F5d6\ntranscript\nundo\nredo\ntranscript\nundo\nplay f6\ntranscript\ninit\ntranscript\nexit\n")
    require(result.stdout.splitlines() == ["f5d6", "f5d6", "f5f6", ""], "Play/undo/redo/branch/reset history differs")


def illegal_moves(ctx):
    result = engine(ctx, "play f5\nplay d6a1\ntranscript\nplay e4\ntranscript\nplay z9\nplay a\ntranscript\nexit\n", allow_errors=True)
    require(result.stdout.splitlines() == ["f5", "f5", "f5"], "Invalid transcript partially changed the board")
    require(result.stderr.count("[ERROR]") == 4, "Invalid input error count differs")


def nnue(ctx):
    problem = ctx.directory / "midgame.txt"
    problem.write_text("-------------------XOO----XXXO----XOO-----OXOO------------------ X\n", encoding="ascii")
    result = ctx.run([ctx.application(), "-noise", "-nobook", "-hash", "18", "-thread", "1",
                      "-seed", "1", "-dpr", "1", "60", "10", "74", "-solve", problem], cwd=ctx.directory)
    log = result.stderr
    require(result.returncode == 0, "NNUE search failed")
    for flag in ("EGAROUCID_NNUE=1", "EGAROUCID_NNUE_MPC_DUAL=1", "EGAROUCID_MPC_ERR_LUT=1",
                 "EGAROUCID_TT_SINGLE_SCAN=1", "EGAROUCID_PV_MO_P51=1", "IS_GGS_3MIN=0",
                 "EGAROUCID_LARGE_PAGES=undef", "EGAROUCID_LARGE_PAGES_TT=undef", "EGAROUCID_LARGE_PAGES_EVAL=undef"):
        require(flag in log.split(), f"Unexpected default in release build, expected {flag}")
    require("NNUE loaded " in log and "width 128 int8 scope 1" in log and "NNUE uncertainty head loaded " in log,
            "Missing W128 residual network or MPC head")
    if "HAS_NO_AVX2=1" in log.split():
        require("EGAROUCID_NNUE_PACKED_W128_SUM=1" not in log and "EGAROUCID_NNUE_W128_VPDPBUSD=0" in log,
                "Generic must not use SIMD NNUE kernels")
    else:
        require("EGAROUCID_NNUE_PACKED_W128_SUM=1" in log, "Missing packed W128 sums")
    require(re.search(r"\|\s*10@74%\s*\|\s*f5\s*\|\s*\+5\s*\|", result.stdout), "NNUE midgame result differs")


def search(ctx):
    result = engine(ctx, "go\ninit\nplay f5\ngo\nexit\n")
    moves = result.stdout.splitlines()
    require(len(moves) == 2, "Expected two quiet search results")
    require(moves[0] in Board().legal(), "Initial search returned illegal move")
    require(moves[1] in Board().replay("f5").legal(), "Search after play returned illegal move")
    hints = engine(ctx, "hint 4\nexit\n").stdout
    hinted = re.findall(r"\|\s*([a-h][1-8])\s*\|", hints)
    require(len(hinted) == 4 and set(hinted) == Board().legal(), "Hints must list all four legal moves once")


def endgame(ctx):
    result = engine(ctx, f"setboard {LAST_MOVE_BOARD} B\ngo\nnew\ngo\nexit\n", ["-showvalue"])
    require(result.stdout.splitlines() == ["a1 64", "a1 64"], "Exact endgame score or new/setboard behavior differs")
    result = engine(ctx, f"setboard {LAST_MOVE_BOARD} W\nplay ps\ngo\nexit\n", ["-noautopass", "-showvalue"])
    require(result.stdout.splitlines() == ["a1 64"], "Explicit pass failed")
    result = engine(ctx, f"setboard {LAST_MOVE_BOARD} W\ngo\ngo\ngo\nexit\n",
                    ["-mode", "3", "-noautopass", "-showvalue"], allow_errors=True)
    require(result.stdout.splitlines() == ["ps", "a1 64"] and result.stderr.count("[ERROR] game over") == 1,
            "Automatic pass or game over produced a spurious move or score")


def endgame_selectivity(ctx):
    info = engine(ctx, extra=["-linfo"]).stdout
    require("99.99%: *" in info and "100%: @" in info, "Missing distinct endgame probability labels")
    rows = [line for line in info.splitlines() if line.lstrip().startswith("|")]
    require(len(rows) == 61 and all(len(row) == len(rows[0]) for row in rows), "Misaligned level table")
    require("1 moves@100%" in rows[1] and rows[-1].count("@") == 60, "Incorrect 100% level display")

    # Two isolated legal moves keep a 36-empty exact search cheap. The ordinary
    # build must reach 100% even above the 3-minute GGS profile's cutoff.
    early = "BBBBBBW-" + "-" * 16 + "B" * 14 + "-" * 18 + "BBBBBBW-"
    late = "B-BBW--B-BBWWWBB--WWWWWBBWBBWWBBWWBBWWBBWBBWB--BWWBBWBW-WWWWWWB-"
    result = ctx.run([ctx.application(), "-noboard", "-noise", "-mode", "3", "-nobook",
                      "-thread", "1", "-hash", "18", "-l", "60", "-dpr", "51", "60", "10", "99.99"],
                     input=f"setboard {early} B\ngo\nanalyze\nsetboard {late} B\ngo\nanalyze\nexit\n")
    require(result.returncode == 0, "Endgame search failed")
    for label in ("36@100%", "10@99.99%"):
        require(f"main end depth {label}" in result.stderr, f"Did not reach {label}")
        require(result.stdout.count(label) == 3, f"Search, played and alternative depths must all show {label}")


def analyze_summary(ctx):
    both = "analyze\nanalyzefast\n"
    commands = f"{both}play f5\n{both}play d6\n{both}exit\n"
    output = engine(ctx, commands, ["-mode", "3"]).stdout
    rows = [[cell.strip() for cell in line.split("|")[1:-1]]
            for line in output.splitlines() if re.match(r"^\|\s*(Black|White)\|", line)]
    expected = []
    for black, white in [(0, 0), (1, 0), (1, 1)]:
        expected.extend([("Black", black), ("White", white)] * 2)
    require(len(rows) == len(expected), "Expected two summary rows per analysis")
    for row, (player, moves) in zip(rows, expected):
        require(len(row) == 8 and row[0] == player, f"Unexpected summary: {row}")
        averages = [row[3], row[6], row[7]]
        if moves:
            require(all(re.fullmatch(r"\d+\.\d{3}", value) for value in averages),
                    f"Missing numeric average for a player with a move: {row}")
        else:
            require(averages == ["-"] * 3 and row[2] == row[5] == "0" and
                    all(field.split() == ["0", "/", "0"] for field in (row[1], row[4])),
                    f"Unexpected summary for a player without moves: {row}")


def threads(ctx, ponder=False):
    commands = "play f5\nchthread 3\ngo\nundo\nchthread 1\ngo\nchthread 0\nchthread abc\nchthread 2x\nchthread 2\nexit\n"
    result = engine(ctx, commands, ["-noise"] + (["-ponder"] if ponder else []), allow_errors=True)
    require(re.findall(r"thread size = (\d+)", result.stderr) == ["1", "3", "1", "2"], "Thread counts differ")
    require(result.stderr.count("[ERROR] thread count must be a positive integer") == 3, "Invalid thread counts accepted")
    moves = result.stdout.splitlines()
    require(len(moves) == 2 and all(move in Board().replay("f5").legal() for move in moves), "Search failed after thread change")


def gtp_responses(ctx, commands):
    result = engine(ctx, "".join(f"{i} {command}\n" for i, command in enumerate(commands, 1)), ["-gtp"])
    responses = re.split(r"\n\s*\n", result.stdout.strip())
    require(len(responses) == len(commands), "GTP response framing/count differs")
    parsed = {}
    for response in responses:
        match = re.fullmatch(r"([=?])(\d+)\s*(.*)", response, re.DOTALL)
        require(match, "Malformed GTP response: " + response)
        require(int(match[2]) not in parsed, "Duplicate GTP response ID")
        parsed[int(match[2])] = (match[1], match[3].strip())
    require(set(parsed) == set(range(1, len(commands) + 1)), "Missing GTP response ID")
    return parsed


def gtp(ctx):
    commands = ["protocol_version", "name", "known_command genmove", "known_command nonsense",
                "gogui-rules_legal_moves", "play black F5", "gogui-rules_side_to_move",
                "gogui-rules_legal_moves", "undo", "gogui-rules_legal_moves", "clear_board",
                "genmove black", "clear_board", "play black A1", "gogui-rules_legal_moves", "quit"]
    parsed = gtp_responses(ctx, commands)
    require(all(status == ("?" if i == 14 else "=") for i, (status, _) in parsed.items()), "Unexpected GTP status")
    require(parsed[1][1] == "2.0" and "Egaroucid" in parsed[2][1], "GTP identity differs")
    require(parsed[3][1] == "true" and parsed[4][1] == "false", "known_command differs")
    for index in (5, 10, 15):
        require(set(parsed[index][1].lower().split()) == Board().legal(), f"GTP initial legal moves differ at {index}")
    require(parsed[7][1] == "white", "GTP side-to-move did not change")
    require(set(parsed[8][1].lower().split()) == Board().replay("f5").legal(), "GTP move/flip differs")
    require(parsed[12][1].lower() in Board().legal(), "GTP genmove illegal")
    side, legal = "gogui-rules_side_to_move", "gogui-rules_legal_moves"
    replies = gtp_responses(ctx, ["play w a1", side, legal, "clear_board", "reg_genmove white", side, legal, "undo", "quit"])
    require(replies[1][0] == "?" and replies[5][0] == "=" and replies[5][1] in {"D6", "E3", "C5", "F4"},
            "Unexpected GTP rejection or candidate")
    for i in (2, 6):
        require(replies[i] == ("=", "black") and set(replies[i + 1][1].lower().split()) == Board().legal(),
                "GTP rejection or candidate query changed the side or legal moves")
    require(replies[8][0] == "?", "GTP candidate query appended history")
    replies = gtp_responses(ctx, ["play black pass", side, "undo", "quit"])
    require(replies[1][0] == "?" and replies[2] == ("=", "black") and replies[3][0] == "?",
            "Illegal GTP pass accepted or changed history")
    forced = ["play B d3", "play W c3", "play B b3", "play W b2", "play B f5", "play W a3", "play B a1", "play W c1"]
    for command, response in (("genmove B", "PASS"), ("play B pass", "")):
        replies = gtp_responses(ctx, [*forced, "reg_genmove B", side, command, side, legal,
                                      "undo", side, legal, "undo", side, legal, "quit"])
        require(all(status == "=" for status, _ in replies.values()), f"GTP error during {command}")
        require(replies[9][1] == "PASS" and replies[10][1] == "black", "Query played a forced pass")
        require(replies[11][1] == response and replies[12][1] == "white" and set(replies[13][1].split()) == {"F6", "E3"},
                f"{command} did not pass to white")
        require(replies[15][1] == "black" and replies[16][1] == "pass", f"Undo skipped the pass after {command}")
        require(replies[18][1] == "white" and set(replies[19][1].split()) == {"E3", "C1", "B1"},
                f"Second undo did not restore the position before c1 after {command}")


def solve_file(ctx):
    problem = ctx.directory / "endgame.txt"
    problem.write_text(LAST_MOVE_BOARD + " B\n", encoding="ascii")
    result = engine(ctx, extra=["-solve", problem])
    require(re.search(r"\|\s*a1\s*\|\s*\+?64\s*\|", result.stdout), "Problem file score/move differs")
    require("total " in result.stdout, "Problem file summary missing")
    base = [ctx.application(), "-nobook", "-hash", "18", "-thread", "1", "-l", "1"]
    for option in ("-solve", "-spt"):
        missing = ctx.run([*base, option, ctx.directory / "missing.txt"])
        require(missing.returncode != 0 and "no problem file" in missing.stderr, f"{option} accepted missing file")
    problem.write_text(LAST_MOVE_BOARD + " B\nbad\n" + LAST_MOVE_BOARD + " B\n", encoding="ascii")
    bad = ctx.run([*base, "-solve", problem])
    require(bad.returncode != 0 and "line 2" in bad.stderr and bad.stdout.count("|") == 16,
            "Invalid problem line must stop the batch after the first result")
    invalid = "?" + LAST_MOVE_BOARD[1:] + " B"
    problem.write_text(invalid + "\n", encoding="ascii")
    bad = ctx.run([*base, "-solve", problem])
    require(bad.returncode != 0 and "invalid board cell 1" in bad.stderr and "a1" not in bad.stdout,
            "Unknown cell treated as an empty square")
    kept = engine(ctx, f"play f5\nsetboard {invalid}\ntranscript\nexit\n", allow_errors=True)
    require(kept.stdout.strip() == "f5" and "invalid board cell" in kept.stderr, "Invalid setboard changed history")
    problem.write_text("B" * 64 + " W\n", encoding="ascii")
    ended = ctx.run([*base, "-solve", problem])
    require(ended.returncode != 0 and "game over" in ended.stderr and "line 1" in ended.stderr and
            "??" not in ended.stdout and "-126" not in ended.stdout, "Terminal problem emitted a fake move")


def solve_random(ctx):
    for moves in (0, 59):
        result = engine(ctx, extra=["-sr", "1", str(moves)])
        board, score = result.stdout.split()
        require(len(board) == 64 and board.count("-") == 60 - moves and abs(int(score)) <= 64,
                "Random board or score differs")
    for count, moves in (("1", "60"), ("1", "-1"), ("0", "1"), ("1", "9x")):
        result = ctx.run([ctx.application(), "-nobook", "-hash", "18", "-thread", "1", "-l", "1", "-sr", count, moves])
        require(result.returncode != 0 and "[ERROR] -sr" in result.stderr and not result.stdout.strip(),
                f"Invalid -sr {count} {moves} was not rejected")


def selfplay(ctx):
    result = engine(ctx, extra=["-selfplay", "1", "0"])
    transcripts = result.stdout.splitlines()
    require(len(transcripts) == 1 and re.fullmatch(r"(?:[a-h][1-8]|ps)+", transcripts[0]), "Self-play transcript missing/malformed")
    require(Board().replay(transcripts[0]).ended(), "Self-play did not reach a terminal legal position")


def book(ctx):
    # The staged release book is read; user-edited document/book.egbk3 is never copied.
    result = engine(ctx, "go\nexit\n", ["-noise"], book=True)
    require(result.stdout.strip() in Board().legal(), "Book search returned illegal move")
    require(re.search(r"imported [1-9]\d* boards to book", result.stderr), "Release book did not load any positions")
    require("level Book" in result.stderr, "Initial search did not use the book")


def level_display(ctx):
    # f5f6 has distinct book and non-book moves; the initial position does not.
    transcript = "f5f6"
    board = Board().replay(transcript)

    def write_book(name, moves, value):
        def position(board):
            player = sum(1 << (63 - i) for i, disc in enumerate(board.cells) if disc == board.turn)
            opponent = sum(1 << (63 - i) for i, disc in enumerate(board.cells) if disc not in (board.turn, "-"))
            return representative(player, opponent)

        positions = {position(board): value}
        for move in moves:
            child = Board().replay(transcript + move)
            positions[position(child)] = -value
        path = ctx.directory / name
        payload = b"DICUORAGE\x03" + struct.pack("<I", len(positions))
        for (player, opponent), score in sorted(positions.items()):
            payload += struct.pack("<QQbbIbbb", player, opponent, score, 1, 1, 127, 64, -1)
        path.write_bytes(payload)
        return path

    def search_level(book_file, expected, extra=(), *, level=1):
        options = ["-noboard", "-noise", "-mode", "3", "-thread", "1", "-hash", "18", "-l", str(level)]
        options += ["-book", book_file] if book_file else ["-nobook"]
        result = ctx.run([ctx.application(), *options, *extra],
                         input=f"play {transcript}\ngo\nexit\n", cwd=ctx.directory)
        require(result.returncode == 0, f"Level display search failed with exit code {result.returncode}")
        rows = [line.split("|")[1:-1] for line in result.stdout.splitlines() if line.startswith("|")]
        require(len(rows) == 2, "Expected header and one search result")
        row = [cell.strip() for cell in rows[1]]
        require(row[0] == expected, f"Expected level {expected}, got {row[0]}")
        require(row[2] in board.legal(), "Level display search returned illegal move")
        require(f"level {expected} depth " in result.stderr, "Debug level differs from table")
        return row, result.stderr

    partial = write_book("partial.egbk3", ["e6"], 64)
    row, log = search_level(partial, "Book")
    require("moves out of book" in log and "better move out of book" not in log,
            "Did not exercise book selection after additional search")
    require(row[1] != "-" and int(row[5]) > 0, "Additional search depth/nodes were lost")
    require(row[2] == "e6", "Expected the only book move")
    row, log = search_level(partial, "Book", level=21)
    require("main mid depth 21@74%" in log, "Did not exercise selective additional search")
    require(row[1] == "21@74%", f"Additional search precision differs: {row[1]}")
    require("level Book depth 21@74%" in log, "Debug additional search precision differs")

    inferior = write_book("inferior.egbk3", ["e6"], -64)
    row, log = search_level(inferior, "1")
    require("better move out of book" in log and row[2] != "e6", "Did not select a better non-book move")

    complete = write_book("complete.egbk3", sorted(board.legal()), 64)
    row, _ = search_level(complete, "Book")
    require(row[1] == "-" and row[5] == "0", "Pure book result unexpectedly searched")
    search_level(None, "1")
    search_level(None, "custom", ["-dpr", "1", "60", "1", "100"])
    search_level(None, "-", ["-time", "1"])


CASES = [
    Case("metadata", "Version, CLI help, command help", metadata),
    Case("argument-error", "Missing CLI argument returns an error", argument_error),
    Case("perft", "Depth-5 move count in both pass modes", perft),
    Case("history", "Play, undo, redo, branch, reset, transcript", history),
    Case("illegal-moves", "Invalid moves roll back without changing history", illegal_moves),
    Case("nnue", "Native release defaults, NNUE weights and midgame search", nnue),
    Case("search", "Legal quiet search results and all initial hints", search),
    Case("endgame", "Exact score, setboard/new, explicit pass", endgame),
    Case("endgame-selectivity", "Fixed 100% and explicit 99.99% searches and analysis", endgame_selectivity),
    Case("analyze-summary", "Analysis summaries before either or both players have moved", analyze_summary),
    Case("threads", "Runtime thread changes and invalid counts", threads),
    Case("settime", "Validate seconds and milliseconds without changing clocks on errors", settime),
    Case("ponder", "Thread changes/search with pondering", lambda ctx: threads(ctx, True)),
    Case("gtp", "Response framing, IDs, play, undo, search, errors", gtp),
    Case("solve-file", "Read and solve an exact endgame file", solve_file),
    Case("solve-random", "Check random board count and move limits", solve_random),
    Case("selfplay", "Full game checked with independent Othello rules", selfplay),
    Case("book", "Load release book and return a legal move", book),
    Case("level-display", "Book, additional search, normal, custom and timed level labels", level_display),
]


if __name__ == "__main__":
    raise SystemExit(run_suite("console", parser_for("console", "Egaroucid_for_Console.exe"), CASES))
