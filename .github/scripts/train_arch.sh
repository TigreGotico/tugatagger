#!/usr/bin/env bash
# Print ARCH=, SEED=, GRID=, VARIANT=, FEATURES=, DIM_ARG= and QUANTIZE_ARG= for the train workflow.
# Usage: train_arch.sh <branch name> <arch input> <seed input> [<grid input: true or false>] [<variant input>] [<features input>] [<dim input>] [<quantize input>]
# A train-run/ branch must be named train-run/<arch>-<seed>[-grid][-full][-morph] with a known arch;
# any other name exits 1. With no -full suffix the variant is clean, with no -morph suffix the features are window-v1.
set -eu
branch="$1"; arch="$2"; seed="$3"; grid="${4:-false}"; variant="${5:-clean}"; features="${6:-window-v1}"; dim="${7:-}"; quantize="${8:-none}"
if [[ "$branch" == train-run/* ]]; then
  if [[ "$branch" =~ ^train-run/(logreg|linearsvc|mlp|nupyml-hashed-linear|nupyml-crf|nupyml-perceptron|nupyml-memm|nupyml-hmm)-([0-9]+)(-grid)?(-full)?(-morph)?$ ]]; then
    arch="${BASH_REMATCH[1]}"; seed="${BASH_REMATCH[2]}"
    grid=$([[ -n "${BASH_REMATCH[3]}" ]] && echo true || echo false)
    variant=$([[ -n "${BASH_REMATCH[4]}" ]] && echo full || echo clean)
    features=$([[ -n "${BASH_REMATCH[5]}" ]] && echo morph-v1 || echo window-v1)
  else
    echo "::error::The branch '$branch' must be named train-run/<arch>-<seed>, with an optional -grid and then an optional -full and then an optional -morph suffix, with arch logreg, linearsvc, mlp or nupyml-<model> (hashed-linear, crf, perceptron, memm, hmm) and a whole-number seed." >&2
    exit 1
  fi
fi
seed="${seed:-13}"
if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
  echo "::error::The seed '$seed' must be a whole number." >&2
  exit 1
fi
if [[ -n "$dim" ]] && { [[ ! "$dim" =~ ^[0-9]+$ ]] || (( dim < 2 || (dim & (dim - 1)) != 0 )); }; then
  echo "::error::The dim '$dim' must be a power of two." >&2
  exit 1
fi
if [[ "$quantize" != none && "$quantize" != int16 ]]; then
  echo "::error::The quantize '$quantize' must be none or int16." >&2
  exit 1
fi
echo "ARCH=${arch:-logreg}"
echo "SEED=$seed"
echo "GRID=$([[ "$grid" == true ]] && echo --grid)"
echo "VARIANT=${variant:-clean}"
echo "FEATURES=${features:-window-v1}"
echo "DIM_ARG=${dim:+--dim $dim}"
echo "QUANTIZE_ARG=$([[ "$quantize" == int16 ]] && echo --quantize int16)"
