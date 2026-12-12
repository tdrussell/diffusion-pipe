"""The shared image model tests (image_model_tests.py) for ComfyPipeline models: subclass ComfyImageModelTests (see
test_z_image.py). ComfyUI normally detects the architecture from the weight files; the model's init_random_* methods
build the same ComfyUI objects from a tiny config instead."""

from tests.models.image_model_tests import NOT_LOADED, ImageModelTests


class ComfyImageModelTests(ImageModelTests):
    text_encoder_type = None          # [[model.text_encoders]] type

    def model_config(self):
        return {
            'diffusion_model': NOT_LOADED,
            'vae': NOT_LOADED,
            'text_encoders': [{'path': NOT_LOADED, 'type': self.text_encoder_type}],
        }

    def diffusion_model(self, model):
        return model.diffusion_model

    def encoders_loaded(self, model):
        return model.vae._model is not None or any(te._model is not None for te in model.text_encoders)

    def encoder_modules(self, model):
        return [model.vae.first_stage_model, *(te.cond_stage_model for te in model.text_encoders)]
