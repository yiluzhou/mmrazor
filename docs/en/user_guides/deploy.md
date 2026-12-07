# Deploy compressed models with MMDeploy (optimize-2026 branch)

This page shows how to convert classifiers compressed with MMRazor -
distilled students and pruned models - to ONNX Runtime and TensorRT with
[MMDeploy](https://github.com/yiluzhou/mmdeploy/tree/optimize-2026), and how
to compare their speed and predictions with PyTorch. Use the
`optimize-2026` branch of MMDeploy, which runs on the same stack (Python
3.13+, PyTorch 2.10+, CUDA 13) with ONNX Runtime 1.32 and TensorRT 11.5,
and adds opt-in CUDA graphs (see below).

MMRazor has two scripts for it in `tools/deployment/`:

- `convert.py` converts a compressed classifier: it prepares the model to
  convert, picks MMDeploy's classification deploy config for the backend and
  precision you choose, and runs MMDeploy's converter.
- `benchmark.py` compares the converted models with the PyTorch model: the
  speed of each, and whether they predict the same classes.

## What can be deployed

| Compressed model                                               | How                                                                            |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| Distillation (KD, WSLD, ...): the student                      | `convert.py` with the distillation config extracts the student and converts it |
| Pruning with a deploy config (Group Fisher, L1-norm, DCFF ...) | `convert.py` with the `*_deploy_*.py` config (it builds the pruned network)    |
| Subnets of NAS (SPOS, ...) and DMCP (`type='sub_model'`)       | not yet: MMDeploy cannot build them                                            |
| Quantized models (PTQ, QAT)                                    | not on this stack: their export uses PyTorch 1.13's quantization interfaces    |

The scripts handle classifiers (MMPretrain models). A distilled student
can also be extracted with
`python tools/model_converters/convert_kd_ckpt_to_student.py CHECKPOINT --out-path DIR`
and deployed with MMPretrain's own `tools/deployment` scripts.

## Install MMDeploy

Install MMDeploy into the environment where MMRazor and MMPretrain are
installed, as described in MMPretrain's
[Deploy](https://github.com/yiluzhou/mmpretrain/blob/optimize-2026/docs/en/user_guides/deploy.md#install-mmdeploy)
guide (ONNX Runtime, TensorRT, MMDeploy's `optimize-2026` branch with its
custom operators and, if you want it, the SDK built with
`-DMMDEPLOY_CODEBASES=mmcls`), then set `MMDEPLOY_DIR` to the MMDeploy
folder.

## Convert a model

A distilled student:

```shell
python tools/deployment/convert.py configs/distill/mmpretrain/kd/kd_logits_resnet34_resnet18_8xb32_in1k.py \
    https://download.openmmlab.com/mmrazor/v1/kd/kl_r18_w3/kd_logits_resnet34_resnet18_8xb32_in1k_w3_20221011_181115-5c6a834d.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/kd_r18
```

A pruned model, with its deploy config and the checkpoint of the
fine-tuned pruned model:

```shell
python tools/deployment/convert.py configs/pruning/mmpretrain/group_fisher/resnet50/group_fisher_act_deploy_resnet50_8xb32_in1k.py \
    https://download.openmmlab.com/mmrazor/v1/pruning/group_fisher/resnet50/act/group_fisher_act_finetune_resnet50_8xb32_in1k.pth \
    --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/gf_r50
```

The targets are those of MMPretrain's script: `ort-fp32`, `ort-fp16`,
`ort-int8` (static, calibrated on the validation set), `ort-int8dyn`,
`trt-fp32`, `trt-fp16` and `trt-int8`. Each gets a folder in `--work-dir`
with the backend model (`end2end.onnx` or `end2end.engine`), the deploy
config (`deploy_cfg.py`), the SDK files and the conversion log. The model
that was converted is written next to them: `model_cfg.py` and `model.pth`
(for a distillation, the student's MMPretrain config and weights).

For pruned models, MMDeploy's model compression task cannot draw its result
on the test image at the end of the conversion yet; the script reports this
and goes on, since the backend model is already written.

## Run and evaluate a converted model

Use MMDeploy's Python API or SDK as for any MMPretrain classifier, with the
`model_cfg.py` of the work folder:

```shell
python $MMDEPLOY_DIR/tools/test.py work_dirs/deploy/gf_r50/trt-fp16/deploy_cfg.py \
    work_dirs/deploy/gf_r50/model_cfg.py \
    --model work_dirs/deploy/gf_r50/trt-fp16/end2end.engine --device cuda
```

To run with CUDA graphs, add `backend_config = dict(cuda_graph=True)` to the
deploy config (in `deploy_cfg.py`, or a config that has it as `_base_`);
they apply to the Python API (`tools/test.py`, `inference_model`), not to
the SDK.

## Compare speed and predictions with PyTorch

```shell
python tools/deployment/benchmark.py configs/pruning/mmpretrain/group_fisher/resnet50/group_fisher_act_deploy_resnet50_8xb32_in1k.py \
    group_fisher_act_finetune_resnet50_8xb32_in1k.pth \
    --work-dir work_dirs/deploy/gf_r50 --device cuda --sdk --images data/imagenet/val --num-images 50
```

It uses the model the conversion wrote (`model_cfg.py`, `model.pth`) and
prints the network time, the end-to-end time through the Python API and the
SDK, and how many images get the same top-1 class as with PyTorch FP32.

Measured on an RTX 3090 and an i9-10850K, batch 1, 50 Imagenette
validation images; network time in ms, and top-1 accuracy on the Imagenette
validation set (3925 images, scored over the 1000 ImageNet classes):

| Model                  | PyTorch FP32 (GPU) | TensorRT FP32 | TensorRT FP16 | PyTorch FP32 (CPU) | ORT FP32 (CPU) | Top-1, PyTorch / TensorRT FP16 / ORT FP32 |
| ---------------------- | ------------------ | ------------- | ------------- | ------------------ | -------------- | ----------------------------------------- |
| KD ResNet-18 (student) | 2.92               | 0.92          | 0.49          | 14.29              | 4.81           | 79.03 / 79.06 / 79.01 %                   |
| Group Fisher ResNet-50 | 7.48               | 1.44          | 0.85          | 28.48              | 10.24          | 83.16 / 83.36 / 83.16 %                   |

The converted models predict the same top-1 class as PyTorch on all 50
images (FP32 and FP16). The pruned ResNet-50 has 16.5 M instead of 25.6 M
parameters: on the CPU, ONNX Runtime runs it in 10.2 ms instead of about
16.7 ms for the unpruned ResNet-50 (MMPretrain's measurement on the same
machine); on the GPU at batch 1, TensorRT FP16 runs both in about 0.85 ms,
since the GPU is not busy enough at batch 1 to profit from fewer channels.

Network on the GPU with CUDA graphs (`benchmark.py --cuda-graph`, MMDeploy
`optimize-2026`), ms per image at batch 1:

| Model                  | TensorRT FP16 | + CUDA graph | TensorRT FP32 | + CUDA graph | ORT CUDA FP32 | + CUDA graph |
| ---------------------- | ------------- | ------------ | ------------- | ------------ | ------------- | ------------ |
| KD ResNet-18 (student) | 0.47          | 0.34         | 0.91          | 0.83         | 1.36          | 0.71         |
| Group Fisher ResNet-50 | 0.87          | 0.54         | 1.47          | 1.24         | 2.94          | 1.17         |

CUDA graphs make TensorRT FP16 1.4 to 1.6 times and ONNX Runtime 1.9 to 2.5
times faster for these small models at batch 1, with the same predictions
(all 50 images get the same top-1 class as PyTorch). End to end, with image
loading and preprocessing, the gain is smaller (TensorRT FP16: 1.56 instead
of 1.79 ms per image for ResNet-18, 2.54 instead of 3.02 ms for the pruned
ResNet-50).
