#!/usr/bin/env bash
# Environment for the official Diffusion Policy code (gym 0.21, pymunk 6.2.1, diffusers 0.11.1)
# on Python 3.10. Run from the repository root, after `make assets`.
set -x
${PYTHON:-python3.10} -m venv .venv || exit 1
source .venv/bin/activate
pip install -q "pip==23.3.1" "setuptools==65.5.0" "wheel==0.38.4" || exit 1
pip install -q "gym==0.21.0" || exit 1
pip install -q "numpy==1.23.5" "torch==2.1.2" --extra-index-url https://download.pytorch.org/whl/cu118 || exit 1
pip install -q "numpy==1.23.5" "numba==0.56.4" "scipy==1.9.3" "zarr==2.12.0" "numcodecs==0.10.2" "hydra-core==1.2.0" "einops==0.4.1" tqdm "dill==0.3.5.1" "scikit-image==0.19.3" "pymunk==6.2.1" "pygame==2.1.2" "shapely==1.8.4" "opencv-python-headless==4.6.0.66" "diffusers==0.11.1" "huggingface_hub==0.11.1" termcolor psutil threadpoolctl av "wandb==0.13.3" "sentry-sdk<2" "protobuf<4" matplotlib pyyaml pytest ruff imageio imageio-ffmpeg "click==8.0.4" pandas "scikit-video==1.1.11" h5py cffi || exit 1
pip install -q --no-deps -e third_party/diffusion_policy || exit 1
pip install -q --no-deps -e . || exit 1
python -c "import torch,gym,pymunk,diffusers,numpy;print('OK',torch.__version__,gym.__version__,pymunk.version,diffusers.__version__,numpy.__version__)"
echo ENV_DONE
