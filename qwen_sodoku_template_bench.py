"""Measure Sudoku template following and unit counting on 9x9 boards."""

import argparse
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import TextIO

from qwen_sudoku_9b9 import (
    ACTIONS,
    BOX_UNITS,
    COLUMN_UNITS,
    DIGITS,
    MAX_NEW_TOKENS,
    ROW_UNITS,
    Board,
    Candidates,
    Move,
    add_dataset_arguments,
    apply_move,
    candidate_cells,
    format_board_context,
    make_prompt,
    parse_move,
    select_puzzles,
)


Cell = tuple[int, int]
UNIT_TYPES = {"row": ROW_UNITS, "box": BOX_UNITS, "column": COLUMN_UNITS}
COUNT_GROUPS = ("zero", "one", "multiple")
DATA_SEED = 153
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


@dataclass(frozen=True)
class CountCase:
    rule: str
    unit: int
    digit: int
    cells: tuple[Cell, ...]

    @property
    def group(self) -> str:
        return COUNT_GROUPS[min(len(self.cells), 2)]


def unit_cases(board: Board, candidates: Candidates, rule: str) -> Iterator[CountCase]:
    for number, unit in enumerate(UNIT_TYPES[rule], start=1):
        present = {board[row - 1][column - 1] for row, column in unit}
        for digit in DIGITS:
            if str(digit) not in present:
                matches = tuple(cell for cell in unit if digit in candidates.get(cell, ()))
                yield CountCase(rule, number, digit, matches)


def full_board_answers(board: Board, candidates: Candidates, rule: str) -> set[Move]:
    if rule == "naked":
        return {(row, column, digits[0]) for (row, column), digits in candidates.items()
                if len(digits) == 1}
    return {(case.cells[0][0], case.cells[0][1], case.digit)
            for case in unit_cases(board, candidates, rule) if len(case.cells) == 1}


def counting_cases(board: Board, rng: Random) -> Iterator[tuple[Board, Candidates, CountCase]]:
    candidates = candidate_cells(board)
    for rule in UNIT_TYPES:
        cases = list(unit_cases(board, candidates, rule))
        # Prefer a singleton whose cell also has other digits, to test hidden singles directly.
        hidden = [case for case in cases if len(case.cells) == 1 and len(candidates[case.cells[0]]) > 1]
        single = hidden or [case for case in cases if len(case.cells) == 1]
        multiple = [case for case in cases if len(case.cells) > 1]
        if single:
            yield board, candidates, rng.choice(single)
        if multiple:
            yield board, candidates, rng.choice(multiple)

    # A solvable board always has a place for every missing digit. Add one legal
    # placement to make zero-match controls with a unit contradiction but no empty candidate list.
    moves = [(r, c, d) for (r, c), digits in candidates.items() for d in digits]
    rng.shuffle(moves)
    pending = dict.fromkeys(UNIT_TYPES)
    for move in moves:
        child = apply_move(board, move)
        child_candidates = candidate_cells(child)
        if not all(child_candidates.values()):
            continue
        for rule in list(pending):
            zero_cases = [case for case in unit_cases(child, child_candidates, rule) if not case.cells]
            if zero_cases:
                yield child, child_candidates, rng.choice(zero_cases)
                del pending[rule]
        if not pending:
            return


def counting_prompt(case: CountCase, board: Board, candidates: Candidates) -> str:
    unit = UNIT_TYPES[case.rule][case.unit - 1]
    description = f"{case.rule} {case.unit}"
    if case.rule == "box":
        row, column = unit[0]
        description = f"the 3x3 box spanning rows {row}-{row + 2} and columns {column}-{column + 2}"
    return (
        f"Use the {case.rule} lookup to find every legal empty cell for digit {case.digit} in {description}.\n"
        "Return every matching cell as a JSON array of [row, column] pairs. "
        "Use the row and column numbers shown below. "
        "Return [] if there are zero matches. Answer with JSON only.\n\n"
        f"{format_board_context(board, candidates)}"
    )


def parse_cells(reply: str) -> tuple[Cell, ...] | None:
    try:
        cells = json.loads(reply)
    except (ValueError, RecursionError):
        return None
    if not isinstance(cells, list):
        return None
    result = []
    for cell in cells:
        if not isinstance(cell, list) or len(cell) != 2:
            return None
        if any(type(index) is not int or index not in DIGITS for index in cell):
            return None
        result.append(tuple(cell))
    if len(set(result)) != len(result):
        return None
    return tuple(sorted(result))


def action_variants(prompt: str, rule: str, original: str, *, sweep: bool) -> dict[str, str]:
    example = NAKED_EXAMPLE if rule == "naked" else HIDDEN_EXAMPLE
    variants = {"current": prompt, "example": f"{example}\n\nActual puzzle:\n{prompt}"}
    if not sweep:
        return variants

    if rule == "naked":
        wordings = {
            "concise": "Find an empty cell with a one-digit candidate list. Return that cell and digit.",
            "checklist": "1. Read an empty cell's candidate list. 2. Count the entries in that list. "
                         "3. If the count is one, use that cell and digit. Otherwise check the next cell.",
            "verify": "Before answering, check the entire candidate list for your chosen empty cell. "
                      "If it contains more than one digit, keep looking for a one-digit list.",
        }
    else:
        wordings = {
            "concise": f"Find a one-location digit entry in the {rule} lookup and use that digit and cell.",
            "checklist": f"1. Find the {rule} lookup. 2. Pick a unit and digit whose location list has "
                         "exactly one entry. 3. Convert that entry into [row, column, digit].",
            "verify": f"Choose a proposed digit and cell. Before answering, check the {rule} lookup "
                      "for that digit in the cell's unit. Confirm the list contains exactly one "
                      "location and that the location matches your chosen cell.",
        }
    if prompt.count(original) != 1:
        raise ValueError("Could not identify the deduction wording. Use the current qwen_sudoku_9b9.py.")
    variants.update({name: prompt.replace(original, wording, 1) for name, wording in wordings.items()})
    return variants


def run_benchmark(
    boards: tuple[Board, ...],
    samples: int,
    seed: int,
    generate: Callable[[str, int, int], str],
    output: TextIO,
    *,
    actions_only: bool = False,
    compare_examples: bool = False,
    prompt_sweep: bool = False,
) -> list[dict]:
    compare_wordings = compare_examples or prompt_sweep
    actions_only = actions_only or compare_wordings
    rng = Random(DATA_SEED)
    records = []
    next_seed = seed

    def record(entry: dict) -> None:
        records.append(entry)
        print(json.dumps(entry), file=output, flush=True)

    for index, board in enumerate(boards, start=1):
        print(f"Puzzle {index:02d}/{len(boards):02d}", flush=True)
        candidates = candidate_cells(board)
        for rule, action in zip(("naked", *UNIT_TYPES), ACTIONS, strict=True):
            expected = full_board_answers(board, candidates, rule)
            prompt = make_prompt(board, candidates, action)
            variants = (
                action_variants(prompt, rule, action, sweep=prompt_sweep)
                if compare_wordings else {"current": prompt}
            )
            for sample in range(1, samples + 1):
                for variant, text in variants.items():
                    reply = generate(text, next_seed, MAX_NEW_TOKENS)
                    correct = parse_move(reply) in expected if expected else reply.strip() == "null"
                    entry = {
                        "mode": "whole_board_move", "puzzle": index, "board": board, "rule": rule,
                        "sample": sample, "seed": next_seed, "expected_moves": sorted(expected),
                        "action": action, "reply": reply, "correct": correct,
                    }
                    if actions_only:
                        entry["prompt"] = text
                    if compare_wordings:
                        entry["prompt_variant"] = variant
                    record(entry)
                next_seed += 1

        if actions_only:
            continue
        for test_board, test_candidates, case in counting_cases(board, rng):
            prompt = counting_prompt(case, test_board, test_candidates)
            for sample in range(1, samples + 1):
                reply = generate(prompt, next_seed, 96)
                record({
                    "mode": "whole_board_count", "puzzle": index, "board": test_board, "rule": case.rule,
                    "unit": case.unit, "digit": case.digit, "group": case.group,
                    "sample": sample, "seed": next_seed, "expected_cells": case.cells,
                    "reply": reply, "correct": parse_cells(reply) == case.cells,
                })
                next_seed += 1
    return records


def accuracy(rows: list[dict]) -> str:
    correct = sum(row["correct"] for row in rows)
    return f"{correct}/{len(rows)} ({correct / len(rows):.1%})" if rows else "n/a"


def rule_accuracy(rows: list[dict]) -> str:
    available = [row for row in rows if row["expected_moves"]]
    unavailable = [row for row in rows if not row["expected_moves"]]
    return f"{accuracy(available):>16} when available | correct null {accuracy(unavailable)}"


def report(records: list[dict]) -> None:
    moves = [row for row in records if row["mode"] == "whole_board_move"]
    print("\nWhole-board move accuracy by requested rule")
    variants = dict.fromkeys(row.get("prompt_variant") for row in moves)
    for variant in variants:
        variant_moves = [row for row in moves if row.get("prompt_variant") == variant]
        if variant is not None:
            print(f"  Prompt: {variant}")
        for rule in dict.fromkeys(row["rule"] for row in variant_moves):
            rows = [row for row in variant_moves if row["rule"] == rule]
            print(f"  {rule:7} {rule_accuracy(rows)}")

    counts = [row for row in records if row["mode"] == "whole_board_count"]
    if not counts:
        return

    print("\nExact matching-cell lists with full-board lookups")
    for label, rows in [("All", counts)] + [
        (group, [row for row in counts if row["group"] == group]) for group in COUNT_GROUPS
    ] + [(rule, [row for row in counts if row["rule"] == rule]) for rule in UNIT_TYPES]:
        print(f"  {label:13} {accuracy(rows):>16}")
    print("Zero-match controls use a locally legal placement that leaves a missing digit with no location.")


def report_sweep(records: list[dict], holdout: int) -> None:
    puzzle_count = max(row["puzzle"] for row in records)
    tune_count = puzzle_count - holdout
    print(f"\nWording selection on puzzles 1-{tune_count}")
    if holdout:
        print(f"Check selected wordings on puzzles {tune_count + 1}-{puzzle_count}")
    print("Rank by exact-rule hits when available, then by correct null replies.")
    names = dict.fromkeys(row["prompt_variant"] for row in records)
    for rule in dict.fromkeys(row["rule"] for row in records):
        tune = {name: [] for name in names}
        check = {name: [] for name in names}
        for row in records:
            if row["rule"] == rule:
                split = tune if row["puzzle"] <= tune_count else check
                split[row["prompt_variant"]].append(row)

        def rank(name: str) -> tuple[int, int]:
            return (
                sum(row["correct"] for row in tune[name] if row["expected_moves"]),
                sum(row["correct"] for row in tune[name] if not row["expected_moves"]),
            )

        ranked = sorted(tune, key=rank, reverse=True)
        print(f"\nWhole-board {rule}")
        for name in ranked:
            print(f"  {name:10} {rule_accuracy(tune[name])}")
        winner = ranked[0]
        tied = [name for name in ranked if rank(name) == rank(winner)]
        print(f"  Selected: {winner}" + (f" (tied: {', '.join(tied)})" if len(tied) > 1 else ""))
        if holdout:
            print(f"  Check {winner:10} {rule_accuracy(check[winner])}")
            if winner != "current":
                print(f"  Check {'current':10} {rule_accuracy(check['current'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local Qwen3 checkpoint directory.")
    add_dataset_arguments(parser)
    parser.add_argument("--samples", type=int, default=2, help="Samples per prompt (default: 2).")
    parser.add_argument("--seed", type=int, default=0, help="First generation seed (default: 0).")
    parser.add_argument("--actions-only", action="store_true",
                        help="Test the four whole-board action prompts without the counting test.")
    parser.add_argument("--compare-examples", action="store_true",
                        help="Compare each action prompt with and without a worked example.")
    parser.add_argument("--prompt-sweep", action="store_true",
                        help="Test five wordings for each whole-board action template.")
    parser.add_argument("--holdout", type=int, default=0,
                        help="Reserve this many final puzzles for checking sweep winners.")
    parser.add_argument("--output", type=Path,
                        help="JSONL path for raw replies and expected answers.")
    args = parser.parse_args()
    boards, _ = select_puzzles(args, parser)
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not 0 <= args.holdout < len(boards):
        parser.error("--holdout must be at least 0 and smaller than the number of puzzles selected")
    if args.holdout and not args.prompt_sweep:
        parser.error("--holdout requires --prompt-sweep")
    actions_only = args.actions_only or args.compare_examples or args.prompt_sweep
    seeds_per_puzzle = len(ACTIONS)
    if not actions_only:
        seeds_per_puzzle += len(UNIT_TYPES) * len(COUNT_GROUPS)
    seeds_needed = len(boards) * args.samples * seeds_per_puzzle
    if not 0 <= args.seed <= 2**32 - seeds_needed:
        parser.error("--seed must allow an unsigned 32-bit seed for each benchmark sample")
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
    configs = {
        limit: GenerationConfig(
            do_sample=True, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=limit,
            eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        )
        for limit in (MAX_NEW_TOKENS, 96)
    }

    def generate(prompt: str, seed: int, token_limit: int) -> str:
        set_seed(seed)
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True,
            enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt",
        ).to(device)
        generated = model.generate(**inputs, generation_config=configs[token_limit], use_model_defaults=False)
        tokens = generated[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(tokens, skip_special_tokens=True).strip()

    if args.dataset is not None:
        print(f"Dataset: {args.dataset}", flush=True)
    print(f"Puzzles: {len(boards)} | Samples per prompt: {args.samples} | Starting seed: {args.seed}")
    default_path = "sudoku_actions.jsonl" if actions_only else "sudoku_template_bench.jsonl"
    if args.compare_examples:
        default_path = "sudoku_examples.jsonl"
    if args.prompt_sweep:
        default_path = "sudoku_prompt_sweep.jsonl"
    output_path = args.output if args.output is not None else Path(default_path)
    with output_path.open("w", encoding="utf-8") as output, torch.inference_mode():
        results = run_benchmark(
            boards, args.samples, args.seed, generate, output,
            actions_only=actions_only, compare_examples=args.compare_examples, prompt_sweep=args.prompt_sweep,
        )
    if args.prompt_sweep:
        report_sweep(results, args.holdout)
    else:
        report(results)
    print(f"Raw replies: {output_path}")


if __name__ == "__main__":
    main()
