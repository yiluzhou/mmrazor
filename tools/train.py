# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import logging
import os
import os.path as osp
import sys

from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.model import is_model_wrapper
from mmengine.runner import Runner

from mmrazor.utils import register_all_modules


def use_expandable_segments():
    """Let PyTorch's CUDA allocator grow and shrink its memory segments.

    By default the allocator keeps blocks cut from fixed segments, which
    fragments memory when tensor sizes change during training. Expandable
    segments keep the reserved memory close to what is allocated. Values in
    ``PYTORCH_CUDA_ALLOC_CONF`` or ``PYTORCH_ALLOC_CONF`` take precedence.
    The setting is read when CUDA memory is first allocated, so this must
    run before that. Expandable segments are only available on Linux. On
    WSL2 a job that needs more memory than the GPU has then fails with an
    out-of-memory error instead of spilling slowly into system memory;
    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`` restores the
    default allocator.
    """
    names = ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF',
             'PYTORCH_HIP_ALLOC_CONF')
    if sys.platform.startswith('linux') and not any(n in os.environ
                                                    for n in names):
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'


def feed_channels_last(runner):
    """Make the data preprocessor of the model return channels-last (NHWC)
    image batches, so that convolutions can use the tensor-core layout."""
    import torch
    model = runner.model.module if is_model_wrapper(
        runner.model) else runner.model

    def to_channels_last(module, args, output):
        inputs = output.get('inputs') if isinstance(output, dict) else None
        if isinstance(inputs, torch.Tensor) and inputs.dim() == 4:
            output['inputs'] = inputs.contiguous(
                memory_format=torch.channels_last)
        return output

    model.data_preprocessor.register_forward_hook(to_channels_last)


def parse_args():
    parser = argparse.ArgumentParser(description='Train an algorithm')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--amp-dtype',
        choices=['float16', 'bfloat16'],
        help='data type of the mixed-precision training enabled by --amp '
        '(default: float16). bfloat16 needs an Ampere (RTX 30 series, A100) '
        'or newer GPU.')
    parser.add_argument(
        '--channels-last',
        action='store_true',
        help='feed the model channels-last (NHWC) images, which makes '
        'convolutions faster on tensor cores, especially with --amp')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='enable automatically scaling LR.')
    parser.add_argument(
        '--resume',
        action='store_true',
        help='resume from the latest checkpoint in the work_dir automatically')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    use_expandable_segments()
    register_all_modules(False)
    args = parse_args()
    if args.amp_dtype is not None and not args.amp:
        raise ValueError('`--amp-dtype` needs `--amp`.')

    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # enable automatic-mixed-precision training
    if args.amp:
        if not getattr(cfg.optim_wrapper, 'constructor', None):
            # MMEngine builds an `OptimWrapper` when the type is omitted
            optim_wrapper = cfg.optim_wrapper.get('type', 'OptimWrapper')
            if optim_wrapper == 'AmpOptimWrapper':
                print_log(
                    'AMP training is already enabled in your config.',
                    logger='current',
                    level=logging.WARNING)
            else:
                assert optim_wrapper == 'OptimWrapper', (
                    '`--amp` is only supported when the optimizer wrapper '
                    f'type is `OptimWrapper` but got {optim_wrapper}.')
                cfg.optim_wrapper.type = 'AmpOptimWrapper'
                cfg.optim_wrapper.loss_scale = 'dynamic'
            if args.amp_dtype is not None:
                cfg.optim_wrapper.dtype = args.amp_dtype
        else:
            architecture = cfg.optim_wrapper.architecture
            if architecture.get('type', 'OptimWrapper') == 'OptimWrapper':
                architecture.type = 'AmpOptimWrapper'
                architecture.loss_scale = 'dynamic'
            if args.amp_dtype is not None:
                architecture.dtype = args.amp_dtype

            # TODO: support amp training for mutator
            # if cfg.optim_wrapper.mutator.type == 'OptimWrapper':
            #     cfg.optim_wrapper.mutator.type = 'AmpOptimWrapper'
            #     cfg.optim_wrapper.mutator.loss_scale = 'dynamic'

    # enable automatically scaling LR
    if args.auto_scale_lr:
        if 'auto_scale_lr' in cfg and \
                'enable' in cfg.auto_scale_lr and \
                'base_batch_size' in cfg.auto_scale_lr:
            cfg.auto_scale_lr.enable = True
        else:
            raise RuntimeError('Can not find "auto_scale_lr" or '
                               '"auto_scale_lr.enable" or '
                               '"auto_scale_lr.base_batch_size" in your'
                               ' configuration file.')

    cfg.resume = args.resume

    # build the runner from config
    runner = Runner.from_cfg(cfg)
    if args.channels_last:
        feed_channels_last(runner)

    # start training
    runner.train()


if __name__ == '__main__':
    main()
