#!/usr/bin/env bash
# Print ARCH= and SEED= for the train workflow.
# Usage: train_arch.sh <branch name> <arch input> <seed input>
# A train-run/ branch must be named train-run/<arch>-<seed> with a known arch; any other name exits 1.
set -eu
branch="$1"; arch="$2"; seed="$3"
if [[ "$branch" == train-run/* ]]; then
  if [[ "$branch" =~ ^train-run/(logreg|linearsvc|mlp)-([0-9]+)$ ]]; then
    arch="${BASH_REMATCH[1]}"; seed="${BASH_REMATCH[2]}"
  else
    echo "::error::The branch '$branch' must be named train-run/<arch>-<seed>, with arch logreg, linearsvc or mlp and a whole-number seed." >&2
    exit 1
  fi
fi
echo "ARCH=${arch:-logreg}"
echo "SEED=${seed:-13}"
