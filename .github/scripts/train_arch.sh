#!/usr/bin/env bash
# Print ARCH=, SEED=, GRID= and VARIANT= for the train workflow.
# Usage: train_arch.sh <branch name> <arch input> <seed input> [<grid input: true or false>] [<variant input>]
# A train-run/ branch must be named train-run/<arch>-<seed>[-grid][-full] with a known arch;
# any other name exits 1. With no -full suffix the variant is clean.
set -eu
branch="$1"; arch="$2"; seed="$3"; grid="${4:-false}"; variant="${5:-clean}"
if [[ "$branch" == train-run/* ]]; then
  if [[ "$branch" =~ ^train-run/(logreg|linearsvc|mlp)-([0-9]+)(-grid)?(-full)?$ ]]; then
    arch="${BASH_REMATCH[1]}"; seed="${BASH_REMATCH[2]}"
    grid=$([[ -n "${BASH_REMATCH[3]}" ]] && echo true || echo false)
    variant=$([[ -n "${BASH_REMATCH[4]}" ]] && echo full || echo clean)
  else
    echo "::error::The branch '$branch' must be named train-run/<arch>-<seed>, with an optional -grid and then an optional -full suffix, with arch logreg, linearsvc or mlp and a whole-number seed." >&2
    exit 1
  fi
fi
seed="${seed:-13}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "::error::The seed '$seed' must be a whole number." >&2
  exit 1
fi
echo "ARCH=${arch:-logreg}"
echo "SEED=$seed"
echo "GRID=$([[ "$grid" == true ]] && echo --grid)"
echo "VARIANT=${variant:-clean}"
