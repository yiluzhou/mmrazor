#!/usr/bin/env bash
# Install MMRazor's OpenMMLab dependencies: MMEngine, MMCV, MMPretrain,
# MMSegmentation and MMPose from the optimize-2026 branches, MMDetection and
# xtcocotools from modernize-2026 (they have no optimize branch).
#
# Upstream mmengine, mmcv, mmdetection, mmpretrain, mmsegmentation and
# mmpose have no releases for Python 3.13+, NumPy 2 and PyTorch 2.10+, so
# they are built from source. PyTorch and torchvision must already be
# installed. mmcv compiles its CUDA operators when CUDA is visible or
# FORCE_CUDA=1 is set (then CUDA_HOME must point to a CUDA toolkit matching
# PyTorch's CUDA version), and only CPU operators otherwise. MMRazor needs
# MMPretrain for classification models; MMDetection, MMSegmentation and
# MMPose only for algorithms on those tasks (and the tests). Used by CI and
# docker/Dockerfile, and mirrors the commands in docs/en/get_started/installation.md.
#
#   FORK=https://github.com/<user> BRANCH=optimize-2026 bash install_deps.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-optimize-2026}
MODERNIZE_BRANCH=${MODERNIZE_BRANCH:-modernize-2026}

python -m pip install -U pip setuptools wheel ninja cython numpy \
    opencv-python-headless
python -m pip install "mmengine @ git+${FORK}/mmengine.git@${BRANCH}"
python -m pip install --no-build-isolation -v \
    "mmcv @ git+${FORK}/mmcv.git@${BRANCH}"
python -m pip install --no-build-isolation \
    "xtcocotools @ git+${FORK}/xtcocoapi.git@${MODERNIZE_BRANCH}"
python -m pip install --no-build-isolation \
    "mmdet @ git+${FORK}/mmdetection.git@${MODERNIZE_BRANCH}" \
    "mmpretrain @ git+${FORK}/mmpretrain.git@${BRANCH}" \
    "mmsegmentation @ git+${FORK}/mmsegmentation.git@${BRANCH}" \
    "mmpose @ git+${FORK}/mmpose.git@${BRANCH}"
