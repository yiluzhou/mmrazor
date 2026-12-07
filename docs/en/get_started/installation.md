# Python 3.13+ and PyTorch 2.10+ (optimize-2026 branch)

The `optimize-2026` branch trains faster than `modernize-2026`, with the
same results; see [Training speed](#training-speed). Like
`modernize-2026` it runs on Python 3.13 and 3.14, PyTorch 2.10 to 2.15,
CUDA 13 and NumPy 2, and uses
[MMPretrain](https://github.com/yiluzhou/mmpretrain/tree/optimize-2026)
for classification models instead of MMClassification 1.x (which does not
install on this stack). The released MMEngine and MMCV packages do not
support this stack, and MMCV publishes no wheels for it, so MMEngine, MMCV,
MMPretrain, MMSegmentation and MMPose are built from their `optimize-2026`
branches, MMDetection and xtcocotools from their `modernize-2026` branches.
The sections further down describe the older stack and do not apply to
this branch.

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
pip install "mmengine @ git+https://github.com/yiluzhou/mmengine.git@optimize-2026"
FORCE_CUDA=1 pip install --no-build-isolation -v "mmcv @ git+https://github.com/yiluzhou/mmcv.git@optimize-2026"
pip install --no-build-isolation \
    "mmpretrain @ git+https://github.com/yiluzhou/mmpretrain.git@optimize-2026" \
    "mmdet @ git+https://github.com/yiluzhou/mmdetection.git@modernize-2026" \
    "mmsegmentation @ git+https://github.com/yiluzhou/mmsegmentation.git@optimize-2026" \
    "xtcocotools @ git+https://github.com/yiluzhou/xtcocoapi.git@modernize-2026" \
    "mmpose @ git+https://github.com/yiluzhou/mmpose.git@optimize-2026"

git clone -b optimize-2026 https://github.com/yiluzhou/mmrazor.git
cd mmrazor
pip install --no-build-isolation -e .
pip install -r requirements/optional.txt   # NAS predictors (pydacefit, pySOT), timm
```

MMDetection, MMSegmentation and MMPose (with xtcocotools) are needed only
for the algorithms on those tasks; leave out those you do not use. The
same steps work in a [uv](https://docs.astral.sh/uv/) virtual environment
with `uv pip` instead of `pip`.

**Docker.** The [Dockerfile](https://github.com/yiluzhou/mmrazor/blob/optimize-2026/docker/Dockerfile)
builds all of the above on the official PyTorch 2.15 / CUDA 13.4 image:

```shell
git clone -b optimize-2026 https://github.com/yiluzhou/mmrazor.git
cd mmrazor
docker build -t mmrazor --build-arg TORCH_CUDA_ARCH_LIST=8.6 docker/
docker run --gpus all --shm-size=8g -it -v /path/to/datasets:/mmrazor/data mmrazor
```

To deploy distilled and pruned classifiers with ONNX Runtime or TensorRT,
see [Deploy](../user_guides/deploy.md).

### Training speed

What is faster on the `optimize-2026` branch, by default and with the same
results (a deterministic epoch of each job below gives bit-identical
weights, optimizer state and losses on both branches):

- **Data loading:** the image decoding and transforms of the MMCV and
  MMPretrain `optimize-2026` branches.
- **Pruning:** dynamic convolution, linear and batch-norm layers select their
  active channels with indices computed once per mask instead of boolean
  masks, which made the CPU wait for the GPU at every indexed tensor, and
  layers that keep all their channels use their weights as they are.
- **Memory:** `tools/train.py` enables PyTorch's expandable CUDA memory
  segments, unless `PYTORCH_CUDA_ALLOC_CONF` is set (set it to
  `expandable_segments:False` for the previous behaviour).

Time per iteration and peak memory, Imagenette images (ImageNet pipeline,
224 x 224), batch 64, one RTX 3090, `tools/train.py` defaults:

| Training                                 | `modernize-2026` | `optimize-2026`  | `--amp`          | `--amp --channels-last` |
| ---------------------------------------- | ---------------- | ---------------- | ---------------- | ----------------------- |
| KD, ResNet-34 teacher, ResNet-18 student | 0.131 s, 1.58 GB | 0.080 s, 1.56 GB | 0.053 s, 0.98 GB | 0.045 s, 0.97 GB        |
| L1-norm pruning of ResNet-34             | 0.201 s, 2.15 GB | 0.115 s, 2.06 GB | 0.089 s, 1.23 GB | 0.080 s, 1.23 GB        |
| SPOS ShuffleNetV2 supernet               | 0.140 s, 3.38 GB | 0.075 s, 3.32 GB | 0.072 s, 1.74 GB | 0.068 s, 1.74 GB        |

Mixed precision is opt-in, because it changes the numerics:

- `--amp` trains with float16 autocast and dynamic loss scaling. It now also
  works for configs that do not name an optimizer wrapper type, which
  includes all KD, pruning and NAS configs on MMPretrain (before, `--amp`
  silently trained them in full precision).
- `--amp-dtype bfloat16` uses bfloat16 instead (Ampere or newer GPUs; as
  fast as float16 here, no loss scaling needed).
- `--channels-last` makes the data preprocessor return channels-last
  (NHWC) batches, which helps convolutions together with `--amp`; alone it
  changes little.

Short trainings on Imagenette (two seeds) with `--amp --channels-last`
reach the accuracy of full-precision training on `modernize-2026` within
the seed-to-seed spread: KD ResNet-18 80.1 % top-1 (80.0 %), L1-norm
pruned and fine-tuned ResNet-34 79.3 % (75.4 %, which varies by 5 points
between seeds), SPOS supernet 13.1 % (14.4 %, 10 epochs).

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
