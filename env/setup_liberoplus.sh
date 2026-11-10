#!/usr/bin/env bash
# LIBERO-plus (robustness benchmark) next to a model's environment, without touching it.
#   usage: bash env/setup_liberoplus.sh vlaadapter      -> env vlaadapter_plus
#          (likewise openvla -> openvla_plus, fastwam -> fastwam_plus)
#
# LIBERO-plus replaces the libero package, so it gets a cloned env and is selected per
# process by embodiq.benchmarks.liberoplus (sys.path + LIBERO_CONFIG_PATH), never via
# ~/.libero. It has no LICENSE file: evaluate with it, do not redistribute it.
#
# At evaluation time its env wrapper needs Wand (ImageMagick) and scikit-image for the
# sensor-noise perturbation. conda-forge ImageMagick needs a newer libstdc++ than the
# system one TensorFlow loads first, so evaluators run with
#   MAGICK_HOME=$PREFIX LD_PRELOAD=$PREFIX/lib/libstdc++.so.6
set -euo pipefail
source "$(dirname "$0")/common.sh"

BASE="${1:?usage: setup_liberoplus.sh <model env, e.g. vlaadapter>}"
PLUS="$EMB_ROOT/LIBERO-plus"
source "$CONDA_ROOT/etc/profile.d/conda.sh"

[ -d "$PLUS" ] || git clone https://github.com/sylvestf/LIBERO-plus.git "$PLUS"
git -C "$PLUS" checkout 4976dc3
# assets.zip (6.4 GB, https://huggingface.co/datasets/Sylvest/LIBERO-plus) unpacks under a
# long build path; its assets/ directory goes to $PLUS/libero/libero/assets
[ -d "$PLUS/libero/libero/assets/scenes" ] || { echo "unzip assets.zip into $PLUS/libero/libero/assets first" >&2; exit 1; }

conda create -y -q --clone "$BASE" -n "${BASE}_plus"
# scikit-image built for the env's NumPy major (FastWAM's env has NumPy 2)
SKIMAGE=$(conda run -n "${BASE}_plus" python -c "import numpy; print('0.25.2' if numpy.__version__[0] == '2' else '0.22.0')")
conda run -n "${BASE}_plus" pip install "Wand==0.6.13" "scikit-image==$SKIMAGE"
conda install -y -q -n "${BASE}_plus" -c conda-forge imagemagick
