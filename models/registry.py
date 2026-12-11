"""`model.type` → pipeline class, imported lazily. Used by train.py and cache_dataset.py.

Model modules capture `utils.common.AUTOCAST_DTYPE` at import time, so get_model_class() refuses to import one before
it is set.
"""
import importlib

from utils import common

# model.type → (module, class)
MODEL_CLASSES = {
    'flux': ('models.flux', 'FluxPipeline'),
    'hunyuan-video': ('models.hunyuan_video', 'HunyuanVideoPipeline'),
    'sdxl': ('models.sdxl', 'SDXLPipeline'),
    'lumina_2': ('models.lumina_2', 'Lumina2Pipeline'),
    'wan': ('models.wan.wan', 'WanPipeline'),
    'chroma': ('models.chroma', 'ChromaPipeline'),
    'sd3': ('models.sd3', 'SD3Pipeline'),
    'cosmos_predict2': ('models.cosmos_predict2', 'CosmosPredict2Pipeline'),
    'anima': ('models.cosmos_predict2', 'CosmosPredict2Pipeline'),
    'qwen_image': ('models.qwen_image', 'QwenImagePipeline'),
    'hunyuan_image': ('models.hunyuan_image', 'HunyuanImagePipeline'),
    'auraflow': ('models.auraflow', 'AuraFlowPipeline'),
    'z_image': ('models.z_image', 'ZImagePipeline'),
    'hunyuan_video_15': ('models.hunyuan_video_15', 'HunyuanVideo15Pipeline'),
    'flux2': ('models.flux2', 'Flux2Pipeline'),
    'ernie_image': ('models.ernie_image', 'ErnieImagePipeline'),
    'ltx2': ('models.ltx2', 'LTX2Pipeline'),
    'ideogram4': ('models.ideogram4', 'Ideogram4Pipeline'),
    'krea2': ('models.krea2', 'Krea2Pipeline'),
    'minimax_h3': ('models.minimax_h3', 'MinimaxH3Pipeline'),
    'minimax_h3_image': ('models.minimax_h3', 'MinimaxH3Pipeline'),
    'qwen_image21': ('models.qwen_image21', 'QwenImage21Pipeline'),
    'moss_image': ('models.moss_image', 'MossImagePipeline'),
}


def check_model_type(model_type):
    if model_type not in MODEL_CLASSES:
        raise NotImplementedError(f'Model type {model_type!r} is not implemented')


def get_model_class(model_type):
    check_model_type(model_type)
    if common.AUTOCAST_DTYPE is None:
        raise RuntimeError('set utils.common.AUTOCAST_DTYPE before importing a model module (see AGENTS.md)')
    module, cls_name = MODEL_CLASSES[model_type]
    return getattr(importlib.import_module(module), cls_name)
