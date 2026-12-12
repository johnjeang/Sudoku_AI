"""Compare greedy, ToT-style, and STATe-of-Thoughts solving on 9x9 puzzles."""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


Board = tuple[str, ...]
Cell = tuple[int, int]
Unit = tuple[Cell, ...]
Move = tuple[int, int, int]
Candidates = dict[Cell, tuple[int, ...]]
DIGITS = range(1, 10)
MAX_NEW_TOKENS = 32
ROW_UNITS = tuple(tuple((row, column) for column in DIGITS) for row in DIGITS)
COLUMN_UNITS = tuple(tuple((row, column) for row in DIGITS) for column in DIGITS)
BOX_UNITS = tuple(
    tuple(
        (row, column)
        for row in range(top, top + 3)
        for column in range(left, left + 3)
    )
    for top in (1, 4, 7)
    for left in (1, 4, 7)
)
UNITS = ROW_UNITS + COLUMN_UNITS + BOX_UNITS

CANDIDATE_FORMAT = (
    "Each candidate line describes one empty cell. A label like r4c7 means row 4, column 7. "
    "The digits after the colon are the allowed digits for that cell, separated by commas."
)

NAKED_SINGLE_ACTION = (
    "Read the candidate lists for the empty cells. Find a cell whose list "
    "contains exactly one digit. Return [row, column, digit] for that cell. "
    "If every empty cell has zero or multiple candidates, return null."
)

# The template benchmark still uses the lookup-based prompts.
ACTIONS = (
    NAKED_SINGLE_ACTION,

    "Use the row lookup. Find a row and digit whose list contains exactly one column. "
    "Return [row, that column, digit]. If every row entry has zero or multiple columns, return null.",

    "Use the box lookup. Find a box and digit whose list contains exactly one [row, column] pair. "
    "Return [row, column, digit] for that pair. If every box entry has zero or multiple pairs, return null.",

    "Use the column lookup. Find a column and digit whose list contains exactly one row. "
    "Return [that row, column, digit]. If every column entry has zero or multiple rows, return null.",
)

CELL_CANDIDATE_ACTIONS = (
    NAKED_SINGLE_ACTION,
    *(
        f"Read the candidate lists for the empty cells in each {unit}. "
        f"Find a digit that appears in exactly one cell's candidate list within some {unit}. "
        "Return [row, column, digit] for that cell and digit. If none exists, return null."
        for unit in ("row", "3x3 box", "column")
    ),
)

NAKED_EXAMPLE = (
    "Example: cell A lists 4 and 8, while cell B lists only 3. "
    "Choose 3 for cell B because its candidate list has exactly one digit. "
    "Cell A still has two choices."
)
HIDDEN_EXAMPLE = (
    "Example lookup for one unit: digit 2 can go in cells A and B, digit 6 can go in cell A, "
    "and digit 9 can go in cells B and C. Choose digit 6 for cell A because its lookup entry "
    "contains one location. The entries for digits 2 and 9 each contain two locations."
)
HIDDEN_CELL_EXAMPLE = (
    "Example: in one row, column, or box, the empty cells are A with candidates [2, 6], "
    "B with [2, 9], and C with [9]. Among those cells, only A lists digit 6, so place 6 in A."
)

# In the two baselines, None selects the same generic prompt every time.
METHOD_ACTIONS = {
    "greedy": (None,),
    "tot": (None,) * len(CELL_CANDIDATE_ACTIONS),
    "state": CELL_CANDIDATE_ACTIONS,
}

# Fixed pilot set. Every puzzle has a unique solution and can be solved
# using naked singles and hidden singles in rows and boxes.
PUZZLES: tuple[Board, ...] = (
    (  # 41 blanks
        "1.7....34",
        "6953....2",
        "234..58.6",
        "9..1.2..7",
        "761..9245",
        ".....7918",
        "8165.3...",
        ".42.6..83",
        ".........",
    ),
    (  # 42 blanks
        ".743.6..9",
        "891.52.6.",
        "..39..4.2",
        "1..86....",
        "9..73.1.8",
        "7..29165.",
        ".5.189...",
        ".19....7.",
        "6..5...9.",
    ),
    (  # 43 blanks
        "796..5...",
        "245.83671",
        ".8..2...5",
        "...8.2...",
        "...391.4.",
        "619..4.3.",
        ".2....96.",
        ".3..5..17",
        ".67.495..",
    ),
    (  # 44 blanks
        "1..3...5.",
        "7..8...46",
        "3.6..5.1.",
        "8..2.417.",
        ".725..4..",
        "43.9.72..",
        "...1..728",
        "217...59.",
        "5...7.6..",
    ),
    (  # 45 blanks
        "....4.2..",
        "4.9.....8",
        "85....943",
        ".4.732...",
        ".7..8.5..",
        "3...6.7..",
        "..452.6.1",
        "2136.7.85",
        ".6...432.",
    ),
    (  # 46 blanks
        "....76...",
        "..8....5.",
        "4..8..96.",
        "...79..1.",
        "..431....",
        "1.562.8..",
        ".89.6.5.7",
        ".465.7.2.",
        ".1.23.648",
    ),
    (  # 47 blanks
        "....318.6",
        "...645.93",
        "..6.7....",
        ".64..7..5",
        ".732..9..",
        "5..1.....",
        "2.5....17",
        "631...4.9",
        "9.75.3...",
    ),
    (  # 48 blanks
        "..1...46.",
        "5.4....98",
        ".......5.",
        "..51...2.",
        "...76.914",
        "4....2.75",
        "35....1..",
        "1.73..546",
        "..651...7",
    ),
    (  # 49 blanks
        "....827.4",
        "..85.4...",
        ".3..7..2.",
        "2..6.713.",
        "..6.35.4.",
        "9.....6..",
        "......57.",
        "1....9..3",
        "542..3.81",
    ),
    (  # 50 blanks
        ".468.....",
        "....92.4.",
        "5.2.61..3",
        ".7...49..",
        "1.4....2.",
        "...6..3..",
        "8.7.4...9",
        "9.32.8...",
        "4..95..6.",
    ),
)


@dataclass(frozen=True)
class SearchResult:
    board: Board
    proposals: int
    duplicate_children: int
    status: str
    fallback_proposals: int = 0
    fallback_placements: int = 0
    fallback_rounds_rescued: int = 0


@dataclass(frozen=True)
class TracedReply:
    parent: Board
    action: str | None
    response: str


@dataclass(frozen=True)
class TracedRound:
    frontier: tuple[Board, ...]
    replies: tuple[TracedReply, ...]
    retained: tuple[Board, ...]
    admitted: tuple[Board, ...]
    guess_blocked_by_budget: bool = False


def add_dataset_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=Path,
                        help="CSV of starting boards and solutions, with an optional missing-cell count.")
    parser.add_argument("--puzzle-column", help="CSV header for starting boards.")
    parser.add_argument("--solution-column", help="CSV header for solutions.")
    parser.add_argument("--limit", type=int, help="Run only the first N puzzles (default: all).")


def dataset_column(
    headers: list[str], requested: str | None, aliases: tuple[str, ...], flag: str
) -> str:
    if requested is not None and requested in headers:
        return requested
    if requested is None:
        normalized = {re.sub(r"[^a-z0-9]", "", header.lower()): header for header in headers}
        for alias in aliases:
            if alias in normalized:
                return normalized[alias]
    raise ValueError(f"could not find a column for {flag}; CSV headers are {headers!r}")


def parse_csv_board(value: str | None, *, allow_blanks: bool) -> Board:
    # Accept compact boards and grids separated by spaces, slashes, or brackets.
    digits = re.sub(r"[\s,;|/\[\]()'\"]", "", value or "")
    allowed = "1234567890." if allow_blanks else "123456789"
    if len(digits) != 81 or any(digit not in allowed for digit in digits):
        expected = "81 cells (digits 1–9, with . or 0 for blanks)" if allow_blanks else "81 digits from 1–9"
        raise ValueError(f"expected {expected}")
    return tuple(digits[start:start + 9].replace("0", ".") for start in range(0, 81, 9))


def count_blanks(board: Board) -> int:
    return sum(row.count(".") for row in board)


def load_csv_puzzles(
    path: Path, *, puzzle_column: str | None = None, solution_column: str | None = None
) -> tuple[tuple[Board, ...], tuple[Board, ...]]:
    boards: list[Board] = []
    solutions: list[Board] = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        headers = reader.fieldnames
        if not headers:
            raise ValueError("expected a CSV header row")
        if len(set(headers)) != len(headers):
            raise ValueError("CSV column names must be unique")
        puzzle = dataset_column(
            headers, puzzle_column,
            ("puzzle", "puzzles", "quiz", "quizzes", "initialboardstate", "initialboard", "initialstate",
             "startingboard", "startboard", "board", "initial", "unsolved", "question", "input", "givens"),
            "--puzzle-column",
        )
        solution = dataset_column(
            headers, solution_column,
            ("solution", "solutions", "solvedboard", "solutionboard", "solved", "finalboardstate",
             "finalboard", "finalstate", "final", "answer", "output"),
            "--solution-column",
        )
        if puzzle == solution:
            raise ValueError("starting boards and solutions need separate columns")
        expected_unit = set("123456789")
        for record in reader:
            try:
                if None in record or any(value is None for value in record.values()):
                    raise ValueError("row has a different number of fields than the header")
                board = parse_csv_board(record[puzzle], allow_blanks=True)
                solved = parse_csv_board(record[solution], allow_blanks=False)
                if any({solved[row - 1][col - 1] for row, col in unit} != expected_unit for unit in UNITS):
                    raise ValueError("solution violates Sudoku row, column, or box rules")
                if not agrees_with_solution(board, solved):
                    raise ValueError("solution conflicts with a starting clue")
            except ValueError as error:
                raise ValueError(f"line {reader.line_num}: {error}") from error
            reported_missing = record.get("missing")
            if reported_missing is not None:
                counted_missing = count_blanks(board)
                try:
                    reported_count = int(reported_missing)
                except ValueError:
                    reported_count = None
                if reported_count != counted_missing:
                    print(
                        f"Warning: {path} line {reader.line_num}: missing={reported_missing!r}. "
                        f"Using {counted_missing} blank cells from the starting board.",
                        file=sys.stderr, flush=True,
                    )
            boards.append(board)
            solutions.append(solved)
    if not boards:
        raise ValueError("CSV contains no puzzles")
    return tuple(boards), tuple(solutions)


def select_puzzles(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[tuple[Board, ...], tuple[Board | None, ...]]:
    if args.dataset is None:
        if args.puzzle_column is not None or args.solution_column is not None:
            parser.error("--puzzle-column and --solution-column require --dataset")
        boards, solutions = PUZZLES, (None,) * len(PUZZLES)
    else:
        try:
            boards, solutions = load_csv_puzzles(
                args.dataset, puzzle_column=args.puzzle_column, solution_column=args.solution_column,
            )
        except (OSError, ValueError, csv.Error) as error:
            parser.error(f"{args.dataset}: {error}")
    limit = args.limit if args.limit is not None else len(boards)
    if not 1 <= limit <= len(boards):
        parser.error(f"--limit must be between 1 and {len(boards)}")
    return boards[:limit], solutions[:limit]


def candidate_cells(board: Board) -> Candidates:
    """Map each blank's 1-based coordinates to its locally legal digits."""
    columns = tuple(zip(*board))
    candidates: Candidates = {}
    for row, line in enumerate(board):
        for column, digit in enumerate(line):
            if digit != ".":
                continue
            box_row = (row // 3) * 3
            box_column = (column // 3) * 3
            blocked = set(line)
            blocked.update(columns[column])
            for box_line in board[box_row:box_row + 3]:
                blocked.update(box_line[box_column:box_column + 3])
            candidates[row + 1, column + 1] = tuple(
                value for value in DIGITS if str(value) not in blocked
            )
    return candidates


def has_unsupported_digit(board: Board, candidates: Candidates) -> bool:
    """Detect a unit missing a digit that no blank in that unit can take."""
    for unit in UNITS:
        supported: set[int] = set()
        for row, column in unit:
            symbol = board[row - 1][column - 1]
            if symbol == ".":
                supported.update(candidates[row, column])
            else:
                supported.add(int(symbol))
        if len(supported) < len(DIGITS):
            return True
    return False


def board_score(board: Board, *, check_units: bool) -> int | None:
    candidates = candidate_cells(board)
    if any(not digits for digits in candidates.values()):
        return None
    if check_units and has_unsupported_digit(board, candidates):
        return None
    return sum(map(len, candidates.values()))


def is_hidden_single(move: Move, candidates: Candidates, unit: Unit) -> bool:
    row, column, digit = move
    cell = (row, column)
    return (
        cell in unit
        and digit in candidates.get(cell, ())
        and all(other == cell or digit not in candidates.get(other, ()) for other in unit)
    )


def has_single_proof(move: Move, candidates: Candidates) -> bool:
    """Check whether a legal move follows from a naked or hidden single."""
    row, column, digit = move
    cell = (row, column)
    if len(candidates[cell]) == 1:
        return True
    box_index = 3 * ((row - 1) // 3) + (column - 1) // 3
    units = (ROW_UNITS[row - 1], COLUMN_UNITS[column - 1], BOX_UNITS[box_index])
    return any(is_hidden_single(move, candidates, unit) for unit in units)


def has_forced_move(candidates: Candidates) -> bool:
    return any(
        has_single_proof((row, column, digit), candidates)
        for (row, column), digits in candidates.items()
        for digit in digits
    )


def labeled_board_grid(board: Board) -> str:
    lines = ["     c1 c2 c3 | c4 c5 c6 | c7 c8 c9"]
    for row_number, row in enumerate(board, start=1):
        if row_number in (4, 7):
            lines.append("   |----------+----------+---------")
        boxes = [" ".join(f"{digit:>2}" for digit in row[start:start + 3]) for start in (0, 3, 6)]
        lines.append(f"r{row_number} | " + " | ".join(boxes))
    return "\n".join(lines)


def format_board_context(
    board: Board, candidates: Candidates, *, include_unit_lookups: bool = True
) -> str:
    """Show the board and per-cell candidates, optionally with the benchmark's lookups."""
    lines = [
        "The entry where row r4 meets column c7 is cell r4c7. A dot is empty. "
        "Dividers mark the 3x3 boxes.",
        labeled_board_grid(board),
        "",
        "Candidate lists by empty cell:",
        CANDIDATE_FORMAT,
    ]
    for (row, column), digits in sorted(candidates.items()):
        values = ", ".join(map(str, digits)) or "none"
        lines.append(f"r{row}c{column}: {values}")
    if not include_unit_lookups:
        return "\n".join(lines)
    lines.extend((
        "",
        "In each lookup, d=[...] lists the legal empty locations for digit d. "
        "An empty list means there are zero legal empty locations for that digit in that unit.",
    ))
    lookups = (
        ("Row lookup (values are column numbers)", "r", ROW_UNITS, lambda cell: cell[1]),
        ("Column lookup (values are row numbers)", "c", COLUMN_UNITS, lambda cell: cell[0]),
        ("Box lookup (values are [row, column] pairs). Boxes are numbered left to right, top to bottom",
         "b", BOX_UNITS, lambda cell: cell),
    )
    for heading, prefix, units, project in lookups:
        lines.extend(("", f"{heading}:"))
        for number, unit in enumerate(units, start=1):
            entries = []
            for digit in DIGITS:
                locations = [project(cell) for cell in unit if digit in candidates.get(cell, ())]
                entries.append(f"{digit}={json.dumps(locations, separators=(',', ':'))}")
            lines.append(f"{prefix}{number} | " + " ".join(entries))
    return "\n".join(lines)


def make_prompt(
    board: Board,
    candidates: Candidates,
    action: str | None,
    *,
    guess: bool = False,
    worked_examples: bool = False,
    include_unit_lookups: bool = True,
) -> str:
    if action is None:
        strategy = "Find a forced placement using the cell candidates"
        strategy += " or any location lookup." if include_unit_lookups else "."
    else:
        strategy = f"Use this deduction to find a forced placement: {action}"
    null_instruction = (
        "If you cannot find a forced placement with the requested approach, return JSON null instead."
    )
    if guess:
        strategy = (
            "Choose one locally legal guess from the candidate lists. "
            "Prefer an empty cell with few candidate digits. A forced move is also acceptable."
        )
        null_instruction = "If you cannot find any legal placement, return JSON null instead."
    prompt = (
        "Propose one legal move for this 9x9 Sudoku. A dot is an empty cell.\n"
        "Place a digit from 1 to 9 in an empty cell. It must not already appear "
        "in that cell's row, column, or 3x3 box.\n"
        "Rows and columns are numbered 1 through 9. The 3x3 boxes start at "
        "rows 1, 4, and 7 and columns 1, 4, and 7.\n"
        f"{strategy}\n"
        "Return exactly one JSON array [row, column, digit] with three integers. "
        "Use the row and column from the cell label and put the digit third.\n"
        f"{null_instruction}\n"
        "Do not include an explanation or Markdown.\n\n"
        f"{format_board_context(board, candidates, include_unit_lookups=include_unit_lookups)}"
    )
    if worked_examples and action is not None and not guess:
        example = NAKED_EXAMPLE
        if action != NAKED_SINGLE_ACTION:
            example = HIDDEN_EXAMPLE if include_unit_lookups else HIDDEN_CELL_EXAMPLE
        return f"{example}\n\nActual puzzle:\n{prompt}"
    return prompt


def parse_move(response: str) -> Move | None:
    try:
        values = json.loads(response)
    except (ValueError, RecursionError):
        return None
    if not isinstance(values, list) or len(values) != 3:
        return None
    if any(type(value) is not int for value in values):
        return None
    row, column, digit = values
    return row, column, digit


def apply_move(board: Board, move: Move) -> Board:
    row, column, digit = move
    line = board[row - 1]
    updated = line[:column - 1] + str(digit) + line[column:]
    return board[:row - 1] + (updated,) + board[row:]


def scored_child(
    parent: Board, candidates: Candidates, move: Move, *, check_units: bool
) -> tuple[Board, int] | None:
    row, column, digit = move
    if digit not in candidates.get((row, column), ()):
        return None
    child = apply_move(parent, move)
    score = board_score(child, check_units=check_units)
    return (child, score) if score is not None else None


def solve_puzzle(
    initial: Board,
    generate: Callable[[str], str],
    *,
    actions: tuple[str | None, ...],
    beam_width: int,
    max_proposals: int,
    trace: list[TracedRound] | None = None,
    check_units: bool = False,
    rank_forced: bool = False,
    guess_fallback: bool = False,
    worked_examples: bool = False,
) -> SearchResult:
    """Use model proposals and local Sudoku checks to expand the frontier."""
    frontier = [initial]
    unsupported_counts = {initial: 0}
    proposals = 0
    duplicates = 0
    fallback_proposals = 0
    fallback_placements = 0
    fallback_rounds_rescued = 0

    def finish(board: Board, status: str) -> SearchResult:
        return SearchResult(
            board, proposals, duplicates, status,
            fallback_proposals=fallback_proposals,
            fallback_placements=fallback_placements,
            fallback_rounds_rescued=fallback_rounds_rescued,
        )

    if not candidate_cells(initial):
        return finish(initial, "solved")

    while True:
        parents_to_expand = (max_proposals - proposals) // len(actions)
        if parents_to_expand == 0:
            return finish(frontier[0], "proposal budget")

        children: dict[Board, tuple[int, int]] = {}
        replies: list[TracedReply] = []

        def add_child(
            parent: Board, candidates: Candidates, move: Move, child: Board, score: int
        ) -> None:
            nonlocal duplicates
            unsupported = unsupported_counts[parent]
            if rank_forced and not has_single_proof(move, candidates):
                unsupported += 1
            rank = (unsupported, score)
            if child in children:
                duplicates += 1
                rank = min(rank, children[child])
            children[child] = rank

        for parent in frontier[:parents_to_expand]:
            candidates = candidate_cells(parent)
            for action in actions:
                prompt = make_prompt(
                    parent, candidates, action, worked_examples=worked_examples, include_unit_lookups=False,
                )
                response = generate(prompt)
                proposals += 1
                if trace is not None:
                    replies.append(TracedReply(parent, action, response))
                move = parse_move(response)
                if move is None:
                    continue
                result = scored_child(parent, candidates, move, check_units=check_units)
                if result is None:
                    continue
                child, score = result
                add_child(parent, candidates, move, child, score)
                if score == 0:
                    if trace is not None:
                        trace.append(
                            TracedRound(tuple(frontier), tuple(replies), (child,), tuple(children))
                        )
                    return finish(child, "solved")

        guess_blocked_by_budget = False
        if guess_fallback and not children and parents_to_expand >= len(frontier):
            for parent in frontier:
                if proposals == max_proposals:
                    guess_blocked_by_budget = True
                    break

                candidates = candidate_cells(parent)
                response = generate(make_prompt(parent, candidates, None, guess=True, include_unit_lookups=False))
                proposals += 1
                fallback_proposals += 1
                if trace is not None:
                    replies.append(TracedReply(parent, "Legal move fallback", response))
                move = parse_move(response)
                if move is None:
                    continue
                result = scored_child(parent, candidates, move, check_units=check_units)
                if result is None:
                    continue
                child, score = result
                if not children:
                    fallback_rounds_rescued += 1
                fallback_placements += 1
                add_child(parent, candidates, move, child, score)
                if score == 0:
                    if trace is not None:
                        trace.append(
                            TracedRound(tuple(frontier), tuple(replies), (child,), tuple(children))
                        )
                    return finish(child, "solved")

        def beam_rank(board: Board) -> tuple[int, bool, int, Board]:
            unsupported, remaining_candidates = children[board]
            lacks_forced_move = rank_forced and not has_forced_move(candidate_cells(board))
            return unsupported, lacks_forced_move, remaining_candidates, board

        retained = sorted(children, key=beam_rank)[:beam_width]
        if trace is not None:
            trace.append(
                TracedRound(
                    tuple(frontier), tuple(replies), tuple(retained), tuple(children),
                    guess_blocked_by_budget,
                )
            )
        if not retained:
            limited = parents_to_expand < len(frontier) or guess_blocked_by_budget
            return finish(frontier[0], "proposal budget" if limited else "stalled")
        frontier = retained
        unsupported_counts = {board: children[board][0] for board in retained}


def reference_solution(board: Board) -> Board | None:
    """Find the fixed pilot puzzle's solution for diagnostics after a run."""
    candidates = candidate_cells(board)
    if not candidates:
        return board
    row, column = min(candidates, key=lambda cell: len(candidates[cell]))
    for digit in candidates[row, column]:
        solved = reference_solution(apply_move(board, (row, column, digit)))
        if solved is not None:
            return solved
    return None


def agrees_with_solution(board: Board, solution: Board) -> bool:
    return all(
        actual == "." or actual == expected
        for actual, expected in zip("".join(board), "".join(solution))
    )


def classify_reply(reply: TracedReply, solution: Board) -> str:
    if reply.response == "null":
        return "null"
    move = parse_move(reply.response)
    if move is None:
        return "malformed"
    row, column, digit = move
    candidates = candidate_cells(reply.parent)
    if digit not in candidates.get((row, column), ()):
        return "illegal"
    child = apply_move(reply.parent, move)
    if agrees_with_solution(child, solution):
        return "solution-compatible"
    candidates = candidate_cells(child)
    if any(not digits for digits in candidates.values()):
        return "legal but leaves a blank with no candidates"
    if has_unsupported_digit(child, candidates):
        return "legal but leaves a row, column, or box without a place for a digit"
    return "legal but off the solution path"


def report_trace(
    initial: Board, trace: list[TracedRound], result: SearchResult, *, csv_solution: Board | None = None
) -> None:
    if result.status == "solved":
        solution = result.board
    else:
        solution = csv_solution if csv_solution is not None else reference_solution(initial)
        if csv_solution is not None:
            print("  Trace compares this run against the CSV reference solution.")
    if solution is None:
        print("  Trace unavailable: the starting puzzle has no reference solution.")
        return
    counts: Counter[str] = Counter(
        classify_reply(reply, solution) for layer in trace for reply in layer.replies
    )
    print("  Trace reply counts: " + ", ".join(f"{label}={count}" for label, count in counts.items()))

    first_loss = None
    for depth, layer in enumerate(trace, start=1):
        if any(agrees_with_solution(board, solution) for board in layer.retained):
            continue
        first_loss = depth
        expanded = {reply.parent for reply in layer.replies}
        if layer.guess_blocked_by_budget:
            cause = "the proposal budget prevented a fallback guess"
        elif any(
            board not in expanded and agrees_with_solution(board, solution)
            for board in layer.frontier
        ):
            cause = "the proposal budget skipped a solution-compatible board"
        elif any(agrees_with_solution(board, solution) for board in layer.admitted):
            cause = "beam pruning dropped the last solution-compatible board"
        else:
            cause = "no proposal extended a solution-compatible board"
        print(f"  First loss of a solution path at placement {depth}: {cause}")
        print_trace_round(layer, solution)
        break

    if result.status == "stalled" and trace and first_loss != len(trace):
        print(f"  Final stall at placement {len(trace)}:")
        print_trace_round(trace[-1], solution)


def print_trace_round(layer: TracedRound, solution: Board) -> None:
    previous = None
    for reply in layer.replies:
        if reply.parent != previous:
            relation = "on" if agrees_with_solution(reply.parent, solution) else "off"
            print(f"    Parent ({relation} the solution path): {' / '.join(reply.parent)}")
            previous = reply.parent
        action = reply.action or "generic prompt"
        print(f"      {action} | {reply.response!r} -> {classify_reply(reply, solution)}")


def missing_cell_summary(missing: int, outcomes: Counter[str]) -> str:
    solved, finished = outcomes["solved"], outcomes.total()
    return (
        f"{missing:2d} missing cells | {solved}/{finished} solved ({solved / finished:.1%}) | "
        f"{outcomes['stalled']} stalled | {outcomes['proposal budget']} budget reached"
    )


def run_benchmark(
    puzzles: tuple[Board, ...],
    solve: Callable[[Board, int], SearchResult],
    *,
    report_guesses: bool = False,
) -> None:
    statuses: Counter[str] = Counter()
    by_missing: dict[int, Counter[str]] = defaultdict(Counter)
    proposals = 0
    duplicates = 0
    fallback_proposals = 0
    fallback_placements = 0
    fallback_rounds_rescued = 0
    for index, board in enumerate(puzzles):
        missing = count_blanks(board)
        print(f"Puzzle {index + 1:02d}  {' / '.join(board)} | {missing} missing cells", flush=True)
        result = solve(board, index)
        statuses[result.status] += 1
        by_missing[missing][result.status] += 1
        proposals += result.proposals
        duplicates += result.duplicate_children
        fallback_proposals += result.fallback_proposals
        fallback_placements += result.fallback_placements
        fallback_rounds_rescued += result.fallback_rounds_rescued
        remaining = count_blanks(result.board)
        print(
            f"  {result.status.upper()} | {result.proposals} proposals | "
            f"{result.duplicate_children} duplicate children | {remaining} blanks left",
            flush=True,
        )
        if result.status == "solved":
            print(f"  Solution: {' / '.join(result.board)}", flush=True)
        if report_guesses:
            print(
                f"  Fallback proposals: {result.fallback_proposals} | "
                f"Accepted: {result.fallback_placements} | "
                f"Rounds rescued: {result.fallback_rounds_rescued}",
                flush=True,
            )
        print(f"  Missing-cell progress | {missing_cell_summary(missing, by_missing[missing])}", flush=True)

    print(f"\nFull puzzles solved: {statuses['solved']}/{len(puzzles)}")
    print(f"Stalled: {statuses['stalled']} | Budget reached: {statuses['proposal budget']}")
    print(f"Total model proposals: {proposals} | Duplicate children: {duplicates}")
    if report_guesses:
        print(
            f"Total fallback proposals: {fallback_proposals} | "
            f"Accepted: {fallback_placements} | Rounds rescued: {fallback_rounds_rescued}"
        )
    print("\nSolve rate by starting missing cells:")
    for missing, outcomes in sorted(by_missing.items()):
        print(f"  {missing_cell_summary(missing, outcomes)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen3 checkpoint directory.")
    parser.add_argument(
        "--method",
        choices=METHOD_ACTIONS,
        required=True,
        help=(
            "greedy: one proposal; tot: four generic samples; "
            "state: one sample per strategy across four strategies."
        ),
    )
    add_dataset_arguments(parser)
    parser.add_argument("--seed", type=int, default=0, help="Starting seed for sampled methods.")
    parser.add_argument(
        "--max-proposals", type=int, default=400,
        help="Proposal cap per puzzle (default: %(default)s).",
    )
    parser.add_argument(
        "--trace", action="store_true", help="Explain where the search lost the solution path."
    )
    parser.add_argument(
        "--check-units",
        action="store_true",
        help="Reject boards where a missing digit has no legal position in a row, column, or box.",
    )
    parser.add_argument(
        "--rank-forced",
        action="store_true",
        help="Rank by fewer unsupported moves, then by whether a naked or hidden single is available.",
    )
    parser.add_argument(
        "--guess-fallback",
        action="store_true",
        help="When an entire round yields no admissible child, ask Qwen for a legal move on each board.",
    )
    parser.add_argument(
        "--worked-examples",
        action="store_true",
        help="Prepend worked examples to STATe's candidate-based action prompts.",
    )
    args = parser.parse_args()

    actions = METHOD_ACTIONS[args.method]
    do_sample = args.method != "greedy"
    beam_width = 3 if do_sample else 1
    boards, solutions = select_puzzles(args, parser)
    if not 0 <= args.seed <= (2**32 - len(boards)):
        parser.error("--seed must allow one unsigned 32-bit seed per puzzle")
    if args.max_proposals < len(actions):
        parser.error(f"--max-proposals must be at least {len(actions)} for {args.method}")
    if not args.model_dir.is_dir():
        parser.error(f"model directory not found: {args.model_dir}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(f"Loading {args.model_dir} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), dtype=dtype, local_files_only=True
    ).to(device).eval()
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20} if do_sample else {}
    generation = GenerationConfig(
        do_sample=do_sample,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )

    def generate(prompt: str) -> str:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        output = model.generate(
            **inputs, generation_config=generation, use_model_defaults=False
        )
        reply_tokens = output[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(reply_tokens, skip_special_tokens=True).strip()

    def solve(board: Board, index: int) -> SearchResult:
        if do_sample:
            set_seed(args.seed + index)
        trace: list[TracedRound] | None = [] if args.trace else None
        result = solve_puzzle(
            board,
            generate,
            actions=actions,
            beam_width=beam_width,
            max_proposals=args.max_proposals,
            trace=trace,
            check_units=args.check_units,
            rank_forced=args.rank_forced,
            guess_fallback=args.guess_fallback,
            worked_examples=args.worked_examples,
        )
        if trace is not None:
            report_trace(board, trace, result, csv_solution=solutions[index])
        return result

    if args.dataset is not None:
        print(f"Dataset: {args.dataset}", flush=True)
    print(
        f"Method: {args.method} | Puzzles: {len(boards)} | Beam width: {beam_width} | "
        f"Proposals per expansion: {len(actions)} | Cap per puzzle: {args.max_proposals}",
        flush=True,
    )
    if do_sample:
        print(f"Model seed starts at {args.seed} and increases by one per puzzle.", flush=True)
    if args.check_units:
        print("Unit contradiction checks enabled.", flush=True)
    if args.rank_forced:
        print(
            "Beam ranks fewer unsupported moves first, then availability of a forced move, "
            "then remaining candidate count.",
            flush=True,
        )
    if args.guess_fallback:
        print("Conditional legal-move prompt enabled (Qwen proposals only).", flush=True)
    if args.method == "state" and args.worked_examples:
        print("STATe action prompts include worked examples using cell candidate lists.", flush=True)
    print("Prompts include the board and per-cell candidate lists.", flush=True)
    with torch.inference_mode():
        run_benchmark(boards, solve, report_guesses=args.guess_fallback)


if __name__ == "__main__":
    main()
