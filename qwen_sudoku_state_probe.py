"""Probe Qwen's Sudoku moves or solve 4x4 puzzles by following one or more paths."""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import islice
from random import Random


MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
Board = tuple[str, str, str, str]
Move = tuple[int, int, int]
DIGITS = range(1, 5)
FRESH_PUZZLE_SEED = 153
ACTIONS = {
    "naked single": (
        "Find an empty cell for which exactly one digit is legal. Place that digit."
    ),
    "hidden single in a row": (
        "Find a digit missing from a row that is legal in exactly one empty cell "
        "of that row. Place it in that cell."
    ),
    "hidden single in a box": (
        "Find a digit missing from a 2x2 box that is legal in exactly one empty "
        "cell of that box. Place it in that cell."
    ),
}

# Dots are blanks. Boards are ordered by decreasing number of clues.
BOARDS: tuple[Board, ...] = (
    ("4.23", "231.", "143.", ".241"),
    ("..23", "2..1", "4132", "3214"),
    ("41.2", "..14", "3421", "..43"),
    (".243", "4...", "2.31", "3124"),
    (".32.", ".21.", "..31", "3142"),
    ("31..", "..31", "431.", "12.3"),
    ("..24", "4..1", ".14.", "24.3"),
    ("43.1", ".13.", "..43", "3..2"),
    ("12.4", "4...", "21..", "..21"),
    (".1.3", ".34.", "3..4", "1..2"),
    ("....", "2.31", "13.4", "...3"),
    ("1..3", "...4", "23.1", ".1.."),
)


def make_prompt(
    board: Board,
    action: str | None = None,
    *,
    show_candidates: bool = False,
    require_forced: bool = False,
) -> str:
    grid = "\n".join(
        f"{row_number}   {' '.join(row)}"
        for row_number, row in enumerate(board, start=1)
    )
    if show_candidates:
        grid += "\n\n" + format_candidates(board)
    strategy = ""
    no_move = ""
    if action is not None:
        strategy = f"Use this deduction to find a forced placement: {ACTIONS[action]}\n"
        no_move = "If you cannot find a move using this deduction, return JSON null instead.\n"
    elif require_forced:
        strategy = "Find a forced placement: a move that must be made to solve the puzzle.\n"
        no_move = "If you cannot find a forced placement, return JSON null instead.\n"
    return (
        "Propose one legal move for this 4x4 Sudoku. A dot is an empty cell.\n"
        "Choose an empty cell and place a digit from 1 to 4 that does not already "
        "appear in its row, column, or 2x2 box.\n"
        "Rows and columns are numbered 1 through 4. The 2x2 boxes start at "
        "rows 1 and 3 and columns 1 and 3.\n"
        f"{strategy}"
        "Return exactly one JSON array [row, column, digit] with three integers.\n"
        f"{no_move}"
        "Do not include an explanation or Markdown.\n\n"
        "    1 2 3 4\n"
        f"{grid}"
    )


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


def illegal_reason(board: Board, move: Move) -> str | None:
    row, column, digit = move
    if any(value not in DIGITS for value in move):
        return "row, column, and digit must each be between 1 and 4"

    row -= 1
    column -= 1
    symbol = str(digit)
    if board[row][column] != ".":
        return "target cell is already filled"
    if symbol in board[row]:
        return "digit already occurs in the row"
    if any(line[column] == symbol for line in board):
        return "digit already occurs in the column"

    box_row = row // 2 * 2
    box_column = column // 2 * 2
    box_rows = board[box_row:box_row + 2]
    if any(symbol in line[box_column:box_column + 2] for line in box_rows):
        return "digit already occurs in the 2x2 box"
    return None


def candidate_cells(board: Board) -> Iterator[tuple[int, int, tuple[int, ...]]]:
    for row, line in enumerate(board, start=1):
        for column, cell in enumerate(line, start=1):
            if cell != ".":
                continue
            allowed = tuple(
                digit
                for digit in DIGITS
                if illegal_reason(board, (row, column, digit)) is None
            )
            yield row, column, allowed


def format_candidates(board: Board) -> str:
    lines = ["Legal digits by empty cell (r = row, c = column):"]
    for row, column, allowed in candidate_cells(board):
        legal_digits = ", ".join(map(str, allowed))
        lines.append(f"  r{row}c{column}: {legal_digits or 'none'}")
    return "\n".join(lines)


def grade_response(board: Board, response: str) -> tuple[str, str]:
    move = parse_move(response)
    if move is None:
        return "FORMAT ERROR", "expected one JSON array with three integers"
    reason = illegal_reason(board, move)
    if reason is not None:
        return "ILLEGAL", reason
    return "LEGAL", f"row {move[0]}, column {move[1]}, digit {move[2]}"


def apply_move(board: Board, move: Move) -> Board:
    row, column, digit = move
    line = board[row - 1]
    updated_line = line[:column - 1] + str(digit) + line[column:]
    return board[:row - 1] + (updated_line,) + board[row:]


def completions(board: Board) -> Iterator[Board]:
    """Enumerate completions of a locally consistent board."""
    for row, line in enumerate(board, start=1):
        if "." in line:
            column = line.index(".") + 1
            for digit in DIGITS:
                move = (row, column, digit)
                if illegal_reason(board, move) is None:
                    yield from completions(apply_move(board, move))
            return
    yield board


def has_completion(board: Board) -> bool:
    return next(completions(board), None) is not None


def make_fresh_puzzles(count: int) -> tuple[Board, ...]:
    """Draw reproducible, uniquely solvable boards with six to nine clues."""
    rng = Random(FRESH_PUZZLE_SEED)
    completed_boards = tuple(completions(("....", "....", "....", "....")))
    seen = set(BOARDS)
    puzzles: list[Board] = []
    for _ in range(max(1_000, 50 * count)):
        solution = rng.choice(completed_boards)
        givens = set(rng.sample(range(16), k=6 + len(puzzles) % 4))
        puzzle = tuple(
            "".join(digit if 4 * row + col in givens else "." for col, digit in enumerate(line))
            for row, line in enumerate(solution)
        )
        if puzzle in seen or len(list(islice(completions(puzzle), 2))) != 1:
            continue
        seen.add(puzzle)
        puzzles.append(puzzle)
        if len(puzzles) == count:
            return tuple(puzzles)
    raise ValueError(f"Could not generate {count} distinct puzzles with unique solutions.")


def follows_action(board: Board, move: Move, action: str) -> bool:
    """Check whether a legal move satisfies the requested deduction pattern."""
    row, column, digit = move
    if action == "naked single":
        alternatives = [(row, column, other) for other in DIGITS]
    elif action == "hidden single in a row":
        alternatives = [(row, other, digit) for other in DIGITS]
    elif action == "hidden single in a box":
        top = 1 + 2 * ((row - 1) // 2)
        left = 1 + 2 * ((column - 1) // 2)
        alternatives = [
            (r, c, digit) for r in range(top, top + 2) for c in range(left, left + 2)
        ]
    else:
        raise ValueError(f"Unknown action: {action}")
    return all(
        alternative == move or illegal_reason(board, alternative) is not None
        for alternative in alternatives
    )


def run_sampled_probe(
    generate_response: Callable[[str], str], *, use_templates: bool, show_candidates: bool
) -> None:
    actions = tuple(ACTIONS) if use_templates else (None,) * len(ACTIONS)
    counts: Counter[str] = Counter()
    preserving_by_action: Counter[str] = Counter()
    follows_by_action: Counter[str] = Counter()
    boards_with_progress = 0
    boards_with_multiple_moves = 0

    for number, board in enumerate(BOARDS, start=1):
        print(f"Board {number:02d}  {' / '.join(board)}")
        distinct_preserving_moves: set[Move] = set()
        for attempt, action in enumerate(actions, start=1):
            label = action if action is not None else f"sample {attempt}"
            response = generate_response(
                make_prompt(board, action, show_candidates=show_candidates, require_forced=True)
            )
            if response == "null":
                counts["NO MOVE"] += 1
                print(f"  {label}: {response!r} -> NO MOVE", flush=True)
                continue
            move = parse_move(response)
            if move is None:
                counts["FORMAT ERROR"] += 1
                print(f"  {label}: {response!r} -> FORMAT ERROR", flush=True)
                continue
            reason = illegal_reason(board, move)
            if reason is not None:
                counts["ILLEGAL"] += 1
                print(f"  {label}: {response!r} -> ILLEGAL ({reason})", flush=True)
                continue

            preserves = has_completion(apply_move(board, move))
            if preserves:
                distinct_preserving_moves.add(move)
            verdict = "KEEPS A SOLUTION" if preserves else "DEAD END"
            counts[verdict] += 1
            template_report = ""
            if action is not None:
                follows = follows_action(board, move, action)
                follows_by_action[action] += int(follows)
                preserving_by_action[action] += int(preserves)
                match = "yes" if follows else "no"
                template_report = f" (matches template: {match})"
            print(f"  {label}: {response!r} -> {verdict}{template_report}", flush=True)

        boards_with_progress += int(bool(distinct_preserving_moves))
        boards_with_multiple_moves += int(len(distinct_preserving_moves) >= 2)
        print(f"  Distinct solution-preserving moves: {len(distinct_preserving_moves)}", flush=True)

    total = len(BOARDS)
    print(f"\nBoards with at least one solution-preserving move: {boards_with_progress}/{total}")
    print(
        "Boards with at least two distinct solution-preserving moves: "
        f"{boards_with_multiple_moves}/{total}"
    )
    print(
        f"Proposals: {counts['KEEPS A SOLUTION']} solution-preserving, "
        f"{counts['DEAD END']} locally legal dead ends, {counts['ILLEGAL']} illegal, "
        f"{counts['FORMAT ERROR']} format errors, {counts['NO MOVE']} no-move replies"
    )
    if use_templates:
        for action in ACTIONS:
            print(
                f"  {action}: {preserving_by_action[action]}/{total} solution-preserving, "
                f"{follows_by_action[action]}/{total} matched the template"
            )


def run_greedy_probe(
    generate_response: Callable[[str], str], *, show_candidates: bool = False
) -> None:
    counts: Counter[str] = Counter()
    for number, board in enumerate(BOARDS, start=1):
        response = generate_response(make_prompt(board, show_candidates=show_candidates))
        verdict, detail = grade_response(board, response)
        counts[verdict] += 1
        print(f"Board {number:02d}  {' / '.join(board)}")
        print(f"  {response!r}  ->  {verdict} ({detail})", flush=True)

    total = len(BOARDS)
    legal = counts["LEGAL"]
    print(f"\nLegal-move rate: {legal}/{total} ({legal / total:.1%})")
    print(f"Illegal moves: {counts['ILLEGAL']}; format errors: {counts['FORMAT ERROR']}")


@dataclass(frozen=True)
class SearchResult:
    board: Board
    proposals: int
    duplicate_children: int
    status: str


def beam_solve(
    initial: Board,
    generate_response: Callable[[str], str],
    *,
    use_templates: bool,
    show_candidates: bool,
    beam_width: int,
    max_proposals: int,
    generic_proposals: int = len(ACTIONS),
) -> SearchResult:
    actions = tuple(ACTIONS) if use_templates else (None,) * generic_proposals
    frontier = [initial]
    proposals = 0
    duplicates = 0
    if all("." not in line for line in initial):
        return SearchResult(initial, proposals, duplicates, "solved")

    while True:
        parents_to_expand = (max_proposals - proposals) // len(actions)
        if parents_to_expand == 0:
            return SearchResult(frontier[0], proposals, duplicates, "proposal budget")

        children: dict[Board, int] = {}
        for parent in frontier[:parents_to_expand]:
            for action in actions:
                prompt = make_prompt(
                    parent, action, show_candidates=show_candidates, require_forced=True
                )
                move = parse_move(generate_response(prompt))
                proposals += 1
                if move is None or illegal_reason(parent, move) is not None:
                    continue

                child = apply_move(parent, move)
                if child in children:
                    duplicates += 1
                    continue
                candidate_counts = [len(allowed) for _, _, allowed in candidate_cells(child)]
                if not candidate_counts:
                    return SearchResult(child, proposals, duplicates, "solved")
                if 0 not in candidate_counts:
                    children[child] = sum(candidate_counts)

        if not children:
            status = "proposal budget" if parents_to_expand < len(frontier) else "stalled"
            return SearchResult(frontier[0], proposals, duplicates, status)
        # Every child fills one cell. Rank equally deep boards by their remaining options.
        frontier = sorted(children, key=lambda board: (children[board], board))[:beam_width]


def run_search_benchmark(
    boards: tuple[Board, ...],
    solve_puzzle: Callable[[Board, int], SearchResult],
) -> None:
    statuses: Counter[str] = Counter()
    proposals = 0
    duplicates = 0
    for number, board in enumerate(boards, start=1):
        print(f"Puzzle {number:02d}  {' / '.join(board)}", flush=True)
        result = solve_puzzle(board, number - 1)
        statuses[result.status] += 1
        proposals += result.proposals
        duplicates += result.duplicate_children
        remaining = sum(line.count(".") for line in result.board)
        print(
            f"  {result.status.upper()} | {result.proposals} proposals | "
            f"{result.duplicate_children} duplicate children | {remaining} blanks left",
            flush=True,
        )
    print(f"\nFull puzzles solved: {statuses['solved']}/{len(boards)}")
    print(f"Stalled: {statuses['stalled']} | Budget reached: {statuses['proposal budget']}")
    print(f"Total model proposals: {proposals} | Duplicate children: {duplicates}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        help="Load the downloaded Qwen model from this directory without network access.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--state-of-thoughts",
        action="store_true",
        help="Try three action templates independently on each board and score the moves.",
    )
    mode.add_argument(
        "--generic-samples",
        action="store_true",
        help="Use the same proposal budget as STATe, repeatedly sampling one generic prompt.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed for the sampled modes.")
    parser.add_argument(
        "--show-candidates",
        action="store_true",
        help="Include the locally legal digits for each empty cell in every prompt.",
    )
    parser.add_argument(
        "--solve",
        action="store_true",
        help="Solve full puzzles. Defaults to a greedy single path unless a sampled mode is set.",
    )
    parser.add_argument(
        "--fresh-puzzles",
        type=int,
        default=0,
        metavar="COUNT",
        help="Generate this many fresh puzzles for --solve. The default uses the pilot boards.",
    )
    parser.add_argument(
        "--beam-width", type=int, default=2, help="Boards retained per depth in sampled solve modes."
    )
    parser.add_argument(
        "--max-proposals", type=int, default=60, help="Maximum model proposals per puzzle."
    )
    args = parser.parse_args()

    do_sample = args.state_of_thoughts or args.generic_samples
    moves_per_board = len(ACTIONS) if do_sample else 1
    beam_width = args.beam_width if do_sample else 1
    if args.fresh_puzzles < 0 or (args.fresh_puzzles and not args.solve):
        parser.error("--fresh-puzzles requires --solve and a nonnegative count")
    if args.solve and beam_width < 1:
        parser.error("--beam-width must be positive")
    if args.solve and args.max_proposals < moves_per_board:
        parser.error(f"--max-proposals must be at least {moves_per_board} in this mode")
    boards = BOARDS
    if args.fresh_puzzles:
        try:
            boards = make_fresh_puzzles(args.fresh_puzzles)
        except ValueError as error:
            parser.error(str(error))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    model_source = args.model_dir or MODEL_ID
    local_only = args.model_dir is not None
    print(f"Loading {model_source} on {device} ({dtype})...", flush=True)
    if args.show_candidates:
        print("Prompts include locally legal digits for each empty cell.")
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_source, dtype=dtype, local_files_only=local_only
    ).to(device).eval()

    sampling = {}
    if do_sample:
        sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
        set_seed(args.seed)
        method = "STATe" if args.state_of_thoughts else "Generic sampling"
        if not args.solve:
            print(f"{method} one-step probe (seed {args.seed}, {len(ACTIONS)} proposals per board)")
    if args.solve:
        if do_sample:
            print(
                f"{method} beam search (seed {args.seed}, beam width {beam_width}, "
                f"at most {args.max_proposals} proposals per puzzle)"
            )
        else:
            print(f"Greedy single-path solve (at most {args.max_proposals} proposals per puzzle)")
        if args.fresh_puzzles:
            print(f"Fresh puzzles: {len(boards)} (puzzle seed {FRESH_PUZZLE_SEED})")
    generation = GenerationConfig(
        do_sample=do_sample,
        max_new_tokens=32,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        **sampling,
    )

    def generate_response(prompt: str) -> str:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(device)
        # Keep checkpoint defaults from overriding the selected decoding settings.
        output = model.generate(
            **inputs, generation_config=generation, use_model_defaults=False
        )
        prompt_length = inputs["input_ids"].shape[1]
        return tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()

    def solve_puzzle(board: Board, index: int) -> SearchResult:
        # A puzzle's random stream is independent of the outcome of earlier puzzles.
        if do_sample:
            set_seed(args.seed + index)
        return beam_solve(
            board,
            generate_response,
            use_templates=args.state_of_thoughts,
            show_candidates=args.show_candidates,
            beam_width=beam_width,
            max_proposals=args.max_proposals,
            generic_proposals=moves_per_board,
        )

    with torch.inference_mode():
        if args.solve:
            run_search_benchmark(boards, solve_puzzle)
        elif do_sample:
            run_sampled_probe(
                generate_response,
                use_templates=args.state_of_thoughts,
                show_candidates=args.show_candidates,
            )
        else:
            run_greedy_probe(generate_response, show_candidates=args.show_candidates)


if __name__ == "__main__":
    main()
