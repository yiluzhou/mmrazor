# Copyright (c) OpenMMLab. All rights reserved.
"""Dynamic ops index their parameters with the indices of the kept channels
(``mask_to_index``) instead of boolean masks: the results must be those of
boolean-mask indexing."""
import pytest
import torch
from torch import nn

from mmrazor.models.architectures.dynamic_ops import (DynamicBatchNorm2d,
                                                      DynamicConv2d,
                                                      DynamicLinear)
from mmrazor.models.architectures.dynamic_ops.mixins.dynamic_mixins import \
    mask_to_index
from mmrazor.models.mutables import SimpleMutableChannel


def _mutable(mask):
    mutable = SimpleMutableChannel(len(mask))
    mutable.current_choice = mask
    return mutable


MASKS = {
    'all': lambda n: torch.ones(n, dtype=torch.bool),
    'some': lambda n: torch.arange(n) % 3 != 1,
}


def test_mask_to_index():
    assert mask_to_index(None) is None
    assert mask_to_index(torch.ones(4, dtype=torch.bool)) is None
    index = mask_to_index(torch.tensor([True, False, True, False]))
    assert index.tolist() == [0, 2]


@pytest.mark.parametrize('in_kind', ['all', 'some'])
@pytest.mark.parametrize('out_kind', ['all', 'some'])
@pytest.mark.parametrize('groups', [1, 6])
def test_conv(in_kind, out_kind, groups):
    if groups > 1:
        in_kind = out_kind  # depth-wise: in follows out
    conv = DynamicConv2d(6, 6 if groups > 1 else 8, 3, groups=groups)
    in_mask = MASKS[in_kind](6)
    out_mask = MASKS[out_kind](conv.out_channels)
    conv.register_mutable_attr('in_channels', _mutable(in_mask))
    conv.register_mutable_attr('out_channels', _mutable(out_mask))
    weight, bias, _ = conv.get_dynamic_params()
    ref = conv.weight[out_mask]
    if groups == 1:
        ref = ref[:, in_mask]
    assert torch.equal(weight, ref)
    assert torch.equal(bias, conv.bias[out_mask])
    x = torch.randn(2, int(in_mask.sum()), 7, 7)
    conv(x).sum().backward()
    grad = conv.weight.grad
    assert torch.equal(grad[~out_mask], torch.zeros_like(grad[~out_mask]))


@pytest.mark.parametrize('in_kind', ['all', 'some'])
@pytest.mark.parametrize('out_kind', ['all', 'some'])
def test_linear(in_kind, out_kind):
    linear = DynamicLinear(6, 9)
    in_mask, out_mask = MASKS[in_kind](6), MASKS[out_kind](9)
    linear.register_mutable_attr('in_features', _mutable(in_mask))
    linear.register_mutable_attr('out_features', _mutable(out_mask))
    weight, bias = linear.get_dynamic_params()
    assert torch.equal(weight, linear.weight[out_mask][:, in_mask])
    assert torch.equal(bias, linear.bias[out_mask])


@pytest.mark.parametrize('kind', ['all', 'some'])
def test_batchnorm_running_stats(kind):
    torch.manual_seed(0)
    mask = MASKS[kind](6)
    dynamic = DynamicBatchNorm2d(6)
    dynamic.register_mutable_attr('num_features', _mutable(mask))
    ref = nn.BatchNorm2d(int(mask.sum()))
    ref.load_state_dict({
        k: v[mask] if v.dim() else v
        for k, v in dynamic.state_dict().items() if 'mutable' not in k
    })
    x = torch.randn(4, int(mask.sum()), 5, 5)
    dynamic.train()
    ref.train()
    for _ in range(2):
        assert torch.equal(dynamic(x), ref(x))
    assert torch.equal(dynamic.running_mean[mask], ref.running_mean)
    assert torch.equal(dynamic.running_var[mask], ref.running_var)
    # the running statistics of pruned channels are left alone
    assert torch.equal(dynamic.running_mean[~mask],
                       torch.zeros(int((~mask).sum())))
    dynamic.eval()
    ref.eval()
    assert torch.equal(dynamic(x), ref(x))
