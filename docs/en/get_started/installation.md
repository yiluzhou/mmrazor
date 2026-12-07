# Python 3.13+ and PyTorch 2.10+ (modernize-2026 branch)

The `modernize-2026` branch runs on Python 3.13 and 3.14, PyTorch 2.10 to
2.15, CUDA 13 and NumPy 2, and uses
[MMPretrain](https://github.com/yiluzhou/mmpretrain/tree/modernize-2026)
for classification models instead of MMClassification 1.x (which does not
install on this stack). The released MMEngine and MMCV packages do not
support this stack, and MMCV publishes no wheels for it, so MMEngine, MMCV,
MMPretrain, MMDetection, MMSegmentation and MMPose are built from their
`modernize-2026` branches. The sections further down describe the older
stack and do not apply to this branch.

Checked against MMRazor 1.0.0 on Python 3.9, PyTorch 2.0 and
MMClassification 1.0:

- The unit tests pass (415), except those skipped for PyTorch 2 (listed
  below), which fail on the original stack too.
- All 136 configs load and build their models the same way (and three QAT
  configs that the original code could not build with PyTorch 2.0 build).
- Released checkpoints give the same accuracy on Imagenette (the ten
  ImageNet classes, scored 1000-way): KD and WSLD ResNet-18, SPOS
  ShuffleNetV2, Group Fisher ResNet-50 and DMCP MobileNetV2 within one of
  3925 images; the LSQ ResNet-18 checkpoint runs (77.9 % top-1).
- Short trainings on Imagenette reach the same accuracy within the
  seed-to-seed spread: KD ResNet-34 to ResNet-18 (80.0 %, MMRazor 1.0:
  79.9 %), L1-norm pruning of ResNet-34 with fine-tuning, and SPOS supernet
  training; LSQ quantization-aware fine-tuning of ResNet-18 trains.

### Install

With Conda (a CUDA 13 toolkit from Conda; to use one installed on the
system, skip the `conda install` line and set `CUDA_HOME` to it):

```shell
conda create --name mmrazor python=3.13 -y
conda activate mmrazor
conda install -y cuda-toolkit=13.4
export CUDA_HOME=$CONDA_PREFIX

pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
export TORCH_CUDA_ARCH_LIST="8.6"   # your GPU's compute capability
export MAX_JOBS=8                    # parallel compile jobs; lower it if memory runs out
pip install -U pip setuptools wheel ninja cython numpy opencv-python-headless
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@modernize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@modernize-2026"
pip install --no-build-isolation \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@modernize-2026" \
    "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmsegmentation @ git+https://github.com/yiluzhou/mmsegmentation.git@modernize-2026" \
    "xtcocotools @ git+https://github.com/yiluzhou/xtcocoapi.git@modernize-2026" \
    "mmpose @ git+https://github.com/yiluzhou/mmpose.git@modernize-2026"

git clone -b modernize-2026 https://github.com/yiluzhou/mmrazor.git
cd mmrazor
pip install --no-build-isolation -e .
pip install -r requirements/optional.txt   # NAS predictors (pydacefit, pySOT), timm
```

MMDetection, MMSegmentation and MMPose (with xtcocotools) are needed only
for the algorithms on those tasks; leave out those you do not use. The
same steps work in a [uv](https://docs.astral.sh/uv/) virtual environment
with `uv pip` instead of `pip`.

**Docker.** The [Dockerfile](https://github.com/yiluzhou/mmrazor/blob/modernize-2026/docker/Dockerfile)
builds all of the above on the official PyTorch 2.15 / CUDA 13.4 image:

```shell
git clone -b modernize-2026 https://github.com/yiluzhou/mmrazor.git
cd mmrazor
docker build -t mmrazor --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
docker run --gpus all --shm-size=8g -it -v /path/to/datasets:/mmrazor/data mmrazor
```

To deploy distilled and pruned classifiers with ONNX Runtime or TensorRT,
see [Deploy](../user_guides/deploy.md).

### Changes from MMRazor 1.0

- **MMPretrain instead of MMClassification.** Configs use `mmpretrain::`
  base configs and `mmpretrain.` types, and the classification config
  folders are named `mmpretrain` (for example
  `configs/distill/mmpretrain/kd`). Your own configs need the same change:
  replace `mmcls` by `mmpretrain`, `PackClsInputs` by `PackInputs` and
  `ClsDataSample` by `DataSample`. Checkpoints of MMRazor 1.0 load
  unchanged.
- **Distillation recorders** work again on recent PyTorch: in-place
  activations are set to not in place, as MMRazor intends (with PyTorch
  2.x this silently did nothing, because modules are stored in a plain
  dict).

### What does not work on this stack

- **Quantization:** quantization-aware training and its checkpoints work
  (QAT, LSQ), but the backend configs for post-training quantization, the
  `AcademicQuantizer`, and the export of quantized models to ONNX use
  PyTorch 1.13's `torch.ao.quantization` interfaces, which PyTorch 2
  changed. They did not work with PyTorch 2.0 either. PTQ also needs
  MMDeploy.
- **DMCP and DSNAS with several GPUs:** their distributed training step
  fails with PyTorch 2.15 (DSNAS also with 2.0); single-GPU training works.

# Installation

## Prerequisites

In this section we demonstrate how to prepare an environment with PyTorch.

MMRazor works on Linux, Windows and macOS. It requires Python 3.6+, CUDA 9.2+ and PyTorch 1.8+.

**Note:**
If you are experienced with PyTorch and have already installed it, just skip this part and jump to the [next section](##installation). Otherwise, you can follow these steps for the preparation.

**Step 0.** Download and install Miniconda from the [official website](https://docs.conda.io/en/latest/miniconda.html).

**Step 1.** Create a conda environment and activate it.

```shell
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

**Step 2.** Install PyTorch following [official instructions](https://pytorch.org/get-started/locally/), e.g.

On GPU platforms:

```shell
conda install pytorch torchvision -c pytorch
```

On CPU platforms:

```shell
conda install pytorch torchvision cpuonly -c pytorch
```

## Installation

We recommend that users follow our best practices to install MMRazor.

### Best Practices

**Step 0.** Install [MMCV](https://github.com/open-mmlab/mmcv) using [MIM](https://github.com/open-mmlab/mim).

```shell
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
```

**Step 1.** Install MMRazor.

Case a: If you develop and run mmrazor directly, install it from source:

```shell
git clone -b main https://github.com/open-mmlab/mmrazor.git
cd mmrazor
pip install -v -e .
# '-v' means verbose, or more output
# '-e' means installing a project in editable mode,
# thus any local modifications made to the code will take effect without reinstallation.
```

Case b: If you use mmrazor as a dependency or third-party package, install it with pip:

```shell
pip install "mmrazor>=1.0.0"
```
