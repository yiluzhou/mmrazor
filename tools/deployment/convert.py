# Copyright (c) OpenMMLab. All rights reserved.
"""Convert a compressed classifier to ONNX Runtime and TensorRT with MMDeploy.

    python tools/deployment/convert.py CONFIG CHECKPOINT \
        --targets ort-fp32 trt-fp16 --work-dir work_dirs/deploy/kd_r18

CONFIG is an MMRazor config of a model that MMPretrain classifies with:

- a **distillation** config (``SingleTeacherDistill`` and the other
  distillation algorithms): the student is extracted from the checkpoint
  (as ``tools/model_converters/convert_kd_ckpt_to_student.py`` does) and
  converted as the MMPretrain model of its config;
- a **pruning deploy** config (``GroupFisherDeploySubModel``,
  ``DCFFDeploySubModel``, ...), which builds the pruned network: it is
  converted as it is.

Subnet configs (``type='sub_model'``: NAS subnets such as SPOS, and DMCP)
are not supported yet, because MMDeploy cannot build them.

The script writes the model config and checkpoint it converts to
``<work-dir>/model_cfg.py`` and ``<work-dir>/model.pth`` (used by
``tools/deployment/benchmark.py``), picks MMDeploy's classification deploy
config for each target, sets the input size, and runs MMDeploy's
``tools/deploy.py``, which writes the backend model (``end2end.onnx`` or
``end2end.engine``) and the SDK files into ``<work-dir>/<target>``.

Targets:

============  ===================================================  ======
Target        Backend model                                        Device
============  ===================================================  ======
ort-fp32      ONNX Runtime, FP32 (runs on the CPU and the CUDA EP)  any
ort-fp16      ONNX Runtime, FP16 weights and compute               any
ort-int8      ONNX Runtime, static INT8 (calibrated)               any
ort-int8dyn   ONNX Runtime, dynamic INT8 (MatMul/Gemm weights)     any
trt-fp32      TensorRT engine, FP32                                 GPU
trt-fp16      TensorRT engine, FP16                                 GPU
trt-int8      TensorRT engine, INT8                                 GPU
============  ===================================================  ======

Quantized models (MMRazor's PTQ/QAT) are not covered: their export needs
PyTorch 1.13's quantization APIs.
"""
import argparse
import os
import os.path as osp
import subprocess
import sys
import time

from mmengine.config import Config

# MMDeploy deploy configs (in MMDeploy's configs/mmpretrain) for each target
DEPLOY_CFGS = {
    'ort-fp32': 'classification_onnxruntime_dynamic.py',
    'ort-fp16': 'classification_onnxruntime-fp16_dynamic.py',
    'ort-int8': 'classification_onnxruntime-int8_dynamic.py',
    'ort-int8dyn': 'classification_onnxruntime-int8-dynquant_dynamic.py',
    'trt-fp32': 'classification_tensorrt_dynamic-224x224-224x224.py',
    'trt-fp16': 'classification_tensorrt-fp16_dynamic-224x224-224x224.py',
    'trt-int8': 'classification_tensorrt-int8_dynamic-224x224-224x224.py',
}
TARGETS = list(DEPLOY_CFGS)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert a compressed classifier with MMDeploy')
    parser.add_argument('config', help='model config file')
    parser.add_argument('checkpoint', help='checkpoint file or URL')
    parser.add_argument(
        '--targets',
        nargs='+',
        default=['ort-fp32'],
        choices=TARGETS,
        help='backends and precisions to convert to')
    parser.add_argument(
        '--work-dir',
        required=True,
        help='output folder; each target gets a subfolder')
    parser.add_argument(
        '--mmdeploy',
        default=os.environ.get('MMDEPLOY_DIR'),
        help='MMDeploy source folder (with tools/ and configs/). Defaults '
        'to $MMDEPLOY_DIR, or the folder of the installed mmdeploy package')
    parser.add_argument(
        '--img',
        help='image for the export and the check of tools/deploy.py '
        '(default: tests/data/tiger.jpeg of MMDeploy)')
    parser.add_argument(
        '--device',
        default='cuda',
        help='device for the conversion (TensorRT needs cuda)')
    parser.add_argument(
        '--calib-dataset-cfg',
        help='config whose val_dataloader gives the INT8 calibration '
        'images (default: the model config\'s)')
    parser.add_argument(
        '--deploy-cfg',
        help='use this deploy config instead of picking one (one target)')
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='skip targets whose backend model exists already')
    return parser.parse_args()


def find_mmdeploy(path):
    if path is None:
        try:
            import mmdeploy
        except ImportError:
            sys.exit('mmdeploy is not installed; install it (see '
                     'docs/en/user_guides/deploy.md) or pass '
                     '--mmdeploy')
        path = osp.dirname(osp.dirname(osp.abspath(mmdeploy.__file__)))
    if not osp.isfile(osp.join(path, 'tools', 'deploy.py')):
        sys.exit(f'{path} is not an MMDeploy source folder (no '
                 'tools/deploy.py); pass --mmdeploy /path/to/mmdeploy')
    return osp.abspath(path)


def input_size(cfg):
    """(width, height) of the network input, from the test pipeline."""
    pipeline = cfg.get('test_pipeline') or \
        cfg.test_dataloader.dataset.pipeline
    for t in reversed(pipeline):
        size = t.get('crop_size') or (t.get('scale')
                                      if t['type'] == 'Resize' else None)
        if size is not None:
            if isinstance(size, int):
                return size, size
            return tuple(size)
    sys.exit('Could not find the input size (a crop or Resize) in the '
             'test pipeline')


def set_input_size(deploy_cfg, size):
    """Make the input shapes of a deploy config match the model."""
    w, h = size
    if deploy_cfg.onnx_config.get('input_shape') is not None:
        deploy_cfg.onnx_config.input_shape = [w, h]
    for item in deploy_cfg.backend_config.get('model_inputs', []):
        for shapes in item.get('input_shapes', {}).values():
            for key in ('min_shape', 'opt_shape', 'max_shape'):
                if key in shapes:
                    shapes[key] = list(shapes[key][:-2]) + [h, w]


def build_deploy_cfg(mmdeploy_dir, target, model_cfg, out_path):
    base = osp.join(mmdeploy_dir, 'configs', 'mmpretrain', DEPLOY_CFGS[target])
    deploy_cfg = Config.fromfile(base)
    set_input_size(deploy_cfg, input_size(model_cfg))
    deploy_cfg.dump(out_path)
    return base


DISTILL_TYPES = ('SingleTeacherDistill', 'DAFLDataFreeDistillation',
                 'DataFreeDistillation', 'OverhaulFeatureDistillation',
                 'SelfDistill', 'FpnTeacherDistill')

# MMDeploy's ModelCompress task cannot visualize its result yet; the backend
# model is written before that step
VIS_ERROR = "add_datasample() got an unexpected keyword argument 'out_file'"


def prepare_model(config, checkpoint, work_dir):
    """Write the model config and checkpoint to convert.

    Returns (config path, checkpoint path, kind).
    """
    import torch
    cfg = Config.fromfile(config)
    model_type = str(cfg.model.get('type', '')).split('.')[-1]
    cfg_out = osp.join(work_dir, 'model_cfg.py')
    ckpt_out = osp.join(work_dir, 'model.pth')
    if model_type in DISTILL_TYPES:
        arch = cfg.model.architecture
        if 'cfg_path' not in arch:
            sys.exit('The student of this distillation config is not given '
                     'by a cfg_path; convert it with its own config.')
        from mmengine.hub import get_config
        student_cfg = get_config(arch.cfg_path)  # also 'mmpretrain::...'
        student_cfg.dump(cfg_out)
        ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = ckpt.get('state_dict', ckpt)
        prefix = 'architecture.'
        student = {
            k[len(prefix):]: v
            for k, v in state.items() if k.startswith(prefix)
        }
        if not student:
            sys.exit(f'No student weights (keys {prefix}*) in {checkpoint}')
        torch.save(
            dict(state_dict=student, meta=ckpt.get('meta', {})), ckpt_out)
        return cfg_out, ckpt_out, 'distilled student'
    if model_type == 'sub_model':
        sys.exit('Subnet configs (type sub_model: NAS subnets, DMCP) are not '
                 'supported yet: MMDeploy cannot build them (it fails, or '
                 'exports a model that predicts wrong classes). Convert a '
                 'distillation config or a pruning deploy config.')
    cfg.dump(cfg_out)
    if osp.lexists(ckpt_out):
        os.remove(ckpt_out)
    os.symlink(osp.abspath(checkpoint), ckpt_out)
    return cfg_out, ckpt_out, model_type or 'model'


def main():
    args = parse_args()
    mmdeploy_dir = find_mmdeploy(args.mmdeploy)
    if args.img is None:
        args.img = osp.join(mmdeploy_dir, 'tests', 'data', 'tiger.jpeg')
    os.makedirs(args.work_dir, exist_ok=True)
    config, checkpoint, kind = prepare_model(args.config, args.checkpoint,
                                             args.work_dir)
    print(f'Converting the {kind} ({config})')
    model_cfg = Config.fromfile(config)
    if args.deploy_cfg and len(args.targets) != 1:
        sys.exit('--deploy-cfg needs exactly one target')
    print(f'Input size (w, h): {input_size(model_cfg)}, '
          f'MMDeploy: {mmdeploy_dir}')

    failed = []
    for target in args.targets:
        out = osp.abspath(osp.join(args.work_dir, target))
        os.makedirs(out, exist_ok=True)
        deploy_cfg = osp.join(out, 'deploy_cfg.py')
        if args.deploy_cfg:
            Config.fromfile(args.deploy_cfg).dump(deploy_cfg)
            base = args.deploy_cfg
        else:
            base = build_deploy_cfg(mmdeploy_dir, target, model_cfg,
                                    deploy_cfg)
        model_file = 'end2end.engine' if target.startswith('trt') \
            else 'end2end.onnx'
        if args.skip_existing and osp.exists(osp.join(out, model_file)):
            print(f'[{target}] exists: {out}')
            continue
        device = 'cuda' if target.startswith('trt') else args.device
        cmd = [
            sys.executable,
            osp.join(mmdeploy_dir, 'tools',
                     'deploy.py'), deploy_cfg, config, checkpoint, args.img,
            '--work-dir', out, '--device', device, '--dump-info'
        ]
        if args.calib_dataset_cfg and target in ('ort-int8', 'trt-int8'):
            cmd += ['--calib-dataset-cfg', args.calib_dataset_cfg]
        print(f'[{target}] {osp.basename(base)} -> {out}', flush=True)
        t0 = time.time()
        with open(osp.join(out, 'convert.log'), 'w') as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        ok = osp.exists(osp.join(out, model_file))
        if ok and ret.returncode != 0:
            with open(osp.join(out, 'convert.log')) as f:
                vis_only = VIS_ERROR in f.read()
            if vis_only:
                print(f'[{target}] MMDeploy could not draw the test image '
                      '(its ModelCompress task cannot visualize yet); the '
                      'backend model was written')
            ok = vis_only
        print(f'[{target}] {"done" if ok else "FAILED"} in '
              f'{time.time() - t0:.0f} s (log: {out}/convert.log)')
        if not ok:
            failed.append(target)
    if failed:
        sys.exit(f'Failed: {" ".join(failed)}')


if __name__ == '__main__':
    main()
