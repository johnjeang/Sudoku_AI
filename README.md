# STATe-of-Thoughts for 4×4 Sudoku

**CS 153 Final Project · John Jeang and Gulinazi Julati**

Can strategy-specific prompts help a language model solve more Sudoku puzzles? This project compares greedy decoding, a Tree-of-Thoughts-style search, and STATe-of-Thoughts using the same Qwen3-8B checkpoint. Qwen proposes one placement at a time. Python computes the legal candidates, checks each proposed placement, and manages the search. The model weights stay frozen.

## Methods

| Method | Move proposals | Search |
| --- | --- | --- |
| Greedy baseline | One deterministic reply to a generic prompt | Follow a single board |
| Tree-of-Thoughts-style baseline (ToT) | Up to three samples from the same generic prompt | Keep up to two boards at each depth |
| STATe-of-Thoughts (STATe) | Up to one sample per strategy template | Use the same beam search as ToT |

STATe uses three templates. A **naked single** is a cell with exactly one legal digit. A **hidden single in a row** is a digit that can go in exactly one empty cell of that row. A **hidden single in a box** applies the same idea to a 2×2 box.

The model returns one placement as `[row, column, digit]` using 1-based coordinates, or `null` if it cannot find one. With `--show-candidates`, every method also sees the locally legal digits for each blank, such as `r2c2: 3, 4`. These digits satisfy the immediate row, column, and box constraints. A locally legal move is **solution-preserving** if the board can still be completed after applying it.

In full-puzzle runs, the search rejects illegal placements, drops any resulting board with a blank that has zero candidates, and merges duplicate boards. It ranks equally deep boards by the total number of legal candidates remaining, preferring smaller totals. The exact Sudoku solver checks uniqueness when generating evaluation boards and scores solution preservation in the one-step probe. Full-puzzle search selects branches using the local checks described above.

## Run on Tufts Pax

Put `qwen_sudoku_state_probe.py` in `final_project` and run these commands from that directory. The examples use the CS 153 `assignment2` Conda environment, which contains PyTorch, Transformers, and the Hugging Face CLI.

### Set up the checkpoint

Run these commands on the Pax login node. The Qwen3-8B download is about 16.4 GB and can be reused across runs.

```bash
module load miniforge/25.3.0
source activate "/cluster/tufts/c26fa1cs0153/$USER/envs/assignment2"

QWEN8_MODEL_DIR="/cluster/tufts/c26fa1cs0153/$USER/models/qwen3-8b"
hf download Qwen/Qwen3-8B --local-dir "$QWEN8_MODEL_DIR"
```

### Compare the three full-puzzle methods

Define this helper in the same terminal session. Each invocation requests one GPU and runs a single method.

```bash
run_sudoku() {
  srun --partition=gpu --gres=gpu:1 --constraint='a100|h100|h200|l40s' \
    --cpus-per-task=4 --mem=32G --time=00:30:00 \
    python qwen_sudoku_state_probe.py --model-dir "$QWEN8_MODEL_DIR" \
    --show-candidates --seed 0 "$@"
}

run_sudoku --solve --fresh-puzzles 24
run_sudoku --solve --fresh-puzzles 24 --generic-samples
run_sudoku --solve --fresh-puzzles 24 --state-of-thoughts
```

All three runs receive the same 24 uniquely solvable puzzles, generated with puzzle seed 153 and six to nine clues per puzzle. Each run has a cap of 60 model proposals per puzzle. The sampled runs use temperature 0.7, top-p 0.8, and top-k 20. The model sampling seed starts at 0 and increments by one per puzzle.

Look for `Full puzzles solved`, `Stalled`, and `Total model proposals` in the summary. The per-puzzle lines let you match outcomes by puzzle number across methods.

### Reproduce the one-step pilot

Use the same helper without `--solve`. The script uses 12 fixed pilot puzzles and scores proposed opening moves.

```bash
run_sudoku --generic-samples
run_sudoku --state-of-thoughts
```

## Results so far

### One-step pilot

Both methods used Qwen3-8B, candidate lists, and three proposals per starting board.

| Method | Boards with at least one solution-preserving move | Boards with at least two distinct solution-preserving moves |
| --- | ---: | ---: |
| ToT-style generic sampling | 10/12 | 0/12 |
| STATe | 12/12 | 5/12 |

### Full-puzzle evaluation

These are the observed results from the first matched run on 24 fresh puzzles. Both sampled methods used the candidate lists, beam width 2, and the same proposal cap.

| Method | Solved | Solve rate | Stalled | Total proposals | Duplicate children |
| --- | ---: | ---: | ---: | ---: | ---: |
| ToT-style baseline | 12/24 | 50.0% | 12 | 447 | 229 |
| STATe | 19/24 | 79.2% | 5 | 658 | 294 |

STATe solved seven more puzzles and made 211 more model proposals across the set. Neither sampled method reached the proposal cap on any puzzle. The greedy single-path result is pending.

## References

- Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://arxiv.org/abs/2305.10601).
- Bamberger et al., [STATe-of-Thoughts: Structured Action Templates for Tree-of-Thoughts](https://arxiv.org/abs/2602.14265).
