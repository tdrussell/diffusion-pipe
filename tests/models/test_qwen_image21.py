"""Qwen-Image 2.1: the shared tests for ComfyUI image models (comfy_image_model_tests.py), with tiny random models."""

import copy

import pytest
import torch
import torch._dynamo.utils

if not torch.cuda.is_available():
    pytest.skip('needs an NVIDIA GPU', allow_module_level=True)

from models import qwen_image21  # noqa: E402
from tests.models.comfy_image_model_tests import ComfyImageModelTests  # noqa: E402
from utils.pipeline import split_pipeline_batch  # noqa: E402

pytestmark = pytest.mark.gpu

TEXT_DIM = 64


class TestQwenImage21(ComfyImageModelTests):
    pipeline_class = qwen_image21.QwenImage21Pipeline
    model_type = 'qwen_image21'
    text_encoder_type = 'qwen_image'
    latent_channels = 64
    spatial_compression = 16
    latent_h, latent_w = 4, 3
    text_dim = TEXT_DIM

    def init_random_diffusion_model(self, model):
        # Head size 128 = sum(axes_dims_rope) (16 + 56 + 56).
        model.init_random_diffusion_model(num_layers=2, num_attention_heads=2, attention_head_dim=128,
                                          context_in_dim=TEXT_DIM)

    def init_random_encoders(self, model):
        model.init_random_vae(dim=16, dec_dim=16)
        # Qwen3-VL-8B. head_dim (128) is fixed: its rotary part must match rope_dims.
        model.init_random_text_encoder(
            vision_config={'hidden_size': 32, 'intermediate_size': 64, 'depth': 1, 'deepstack_visual_indexes': [0]},
            hidden_size=TEXT_DIM, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1,
        )

    def gradients(self, model, layers, batch):
        x, label = batch
        x = tuple(t.detach().clone().cuda().requires_grad_(t.is_floating_point()) for t in x)
        for layer in layers:
            x = layer(x)
        loss = model.get_loss_fn()(x, tuple(t.cuda() for t in label))
        loss.backward()
        params = [p for p in model.diffusion_model.parameters() if p.requires_grad]
        grads = [p.grad.float().cpu() for p in params]
        for p in params:
            p.grad = None
        return loss.item(), grads

    def check_same_gradients(self, a, b):
        assert a[0] == pytest.approx(b[0], rel=1e-2)
        for x, y in zip(a[1], b[1], strict=True):
            assert (x - y).norm() <= 0.1 * x.norm() + 1e-6

    @pytest.mark.parametrize('lengths', [(24, 24), (5, 40)], ids=['no_padding', 'padding'])
    def test_compile(self, lengths):
        # torch.compile must capture a block without graph breaks (fullgraph), in one graph that all blocks share:
        # recompiling per block reaches the recompile limit, after which the remaining blocks silently run uncompiled.
        torch.manual_seed(0)
        model = self.make_model('lora')
        batch = split_pipeline_batch(model.prepare_inputs(self.make_batch(with_mask=False, lengths=lengths)), 1)[0]
        expected = self.gradients(model, model.to_layers(), batch)

        torch.compiler.reset()
        torch._dynamo.utils.counters.clear()
        layers = model.to_layers()
        blocks = [layer for layer in layers if isinstance(layer, qwen_image21.TransformerLayer)]
        assert len(blocks) > 1
        for layer in blocks:
            layer.compile(dynamic=True, fullgraph=True)
        self.check_same_gradients(self.gradients(model, layers, batch), expected)
        assert torch._dynamo.utils.counters['stats']['unique_graphs'] == 1

    @pytest.mark.parametrize('compile_model', [False, True], ids=['eager', 'compile'])
    def test_block_swap(self, compile_model):
        # Moving blocks back to the GPU in the backward pass relies on the blocks' module hooks.
        torch.manual_seed(0)
        model = self.make_model('lora')
        blocks = model.diffusion_model.transformer_blocks
        blocks.extend(copy.deepcopy(blocks[i % 2]) for i in range(2))
        batch = split_pipeline_batch(model.prepare_inputs(self.make_batch(with_mask=False)), 1)[0]
        expected = self.gradients(model, model.to_layers(), batch)
        model.config['reentrant_activation_checkpointing'] = False
        model.enable_block_swap(2)
        layers = model.to_layers()
        if compile_model:
            for layer in layers:
                layer.compile(dynamic=True)
        for _ in range(2):
            self.check_same_gradients(self.gradients(model, layers, batch), expected)
