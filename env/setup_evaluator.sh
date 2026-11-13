#!/usr/bin/env bash
# The evaluator alone: LIBERO + EmbodiQ, no model code, no GPU needed for the model.
#   usage: bash env/setup_evaluator.sh            -> conda env embodiq_eval
#
# Models are evaluated through a policy server (embodiq.remote; openpi-compatible), so
# this env needs only the simulator. torch is the CPU build, needed only to read LIBERO's
# initial-state files. Rendering is EGL (MUJOCO_GL=egl): on an NVIDIA GPU, or without one
# on Mesa's software device (llvmpipe, a 400-step episode takes ~2 min on CPU):
#   export __EGL_VENDOR_LIBRARY_FILENAMES=$CONDA_PREFIX/share/glvnd/egl_vendor.d/50_mesa.json
#   export LD_LIBRARY_PATH=$CONDA_PREFIX/lib CUDA_VISIBLE_DEVICES=
#   export MUJOCO_EGL_DEVICE_ID=<index of "Mesa Project" in: python tools/egl_devices.py>
# Software and GPU rasterization may differ in the last bits; results record the renderer.
set -euo pipefail
source "$(dirname "$0")/common.sh"
ENV=embodiq_eval
LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01
source "$CONDA_ROOT/etc/profile.d/conda.sh"

conda create -y -q -n "$ENV" -c conda-forge python=3.10 mesalib
conda activate "$ENV"
pip install -q torch==2.2.0 --index-url https://download.pytorch.org/whl/cpu
pip install -q numpy==1.26.4 mujoco==3.3.2 robosuite==1.4.1 bddl==1.0.1 easydict==1.9 gym==0.25.2 \
    cloudpickle h5py imageio imageio-ffmpeg matplotlib termcolor tqdm pyyaml huggingface_hub future \
    pyopengl pillow msgpack websockets

[ -d "$EMB_ROOT/LIBERO" ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$EMB_ROOT/LIBERO"
git -C "$EMB_ROOT/LIBERO" checkout -q "$LIBERO_COMMIT"
# a .pth, not `pip install -e`: upstream LIBERO does not track libero/__init__.py (env/setup_libero.sh)
echo "$EMB_ROOT/LIBERO" > "$(python -c 'import site; print(site.getsitepackages()[0])')/embodiq-libero.pth"
pip install -q --no-deps -e "$(cd "$(dirname "$0")/.." && pwd)"
python -c "import embodiq.remote.client, libero.libero.benchmark, robosuite, mujoco; print('evaluator ready')"
