#!/usr/bin/env bash
# Print ARCH=, SEED= and GRID= for the train workflow.
# Usage: train_arch.sh <branch name> <arch input> <seed input> [<grid input: true or false>]
# A train-run/ branch must be named train-run/<arch>-<seed> or train-run/<arch>-<seed>-grid
# with a known arch; any other name exits 1.
set -eu
branch="$1"; arch="$2"; seed="$3"; grid="${4:-false}"
if [[ "$branch" == train-run/* ]]; then
  if [[ "$branch" =~ ^train-run/(logreg|linearsvc|mlp)-([0-9]+)(-grid)?$ ]]; then
    arch="${BASH_REMATCH[1]}"; seed="${BASH_REMATCH[2]}"
    grid=$([[ -n "${BASH_REMATCH[3]}" ]] && echo true || echo false)
  else
    echo "::error::The branch '$branch' must be named train-run/<arch>-<seed> or train-run/<arch>-<seed>-grid, with arch logreg, linearsvc or mlp and a whole-number seed." >&2
    exit 1
  fi
fi
echo "ARCH=${arch:-logreg}"
echo "SEED=${seed:-13}"
echo "GRID=$([[ "$grid" == true ]] && echo --grid)"
