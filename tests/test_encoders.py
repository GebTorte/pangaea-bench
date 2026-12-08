import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from pangaea.encoders.base import Encoder


# Some encoders configs depend on dataset configs (via interpolation), exclude them for now.
# TODO: include dofa which depends on dataset.bands
# TODO: include prithvi which depends on dataset.multi_temporal
# TODO: include ssl4eo_mae_sar, ssl4eo_mae_optical, unet_encoder which depends on dataset.img_size
@pytest.mark.parametrize(
    "config_name",
    [
        "croma_joint",
        "croma_optical",
        "croma_sar",
        # "dofa",
        "gfmswin",
        # "prithvi"
        "remoteclip",
        #"satlasnet",
        "satlasnet_si",
        "scalemae",
        "scalemae",
        "spectralgpt",
        "ssl4eo_data2vec",
        "ssl4eo_dino",
        "ssl4eo_mae_optical",
        # "ssl4eo_mae_sar",
        # "ssl4eo_moco",
        # "unet_encoder",
        "thor",
        "thor2",
        "thor_basic_vit_large",
        "thor_basic_vit_large_rgb",
        "thor_mae",
        "thor_mae_base",
        "thor_mae_base_patch",
        "thor_mae_base_patch_v1",
        "thor_mae_large",
        "thor_mae_small",
        "thor_mae_tiny",
        "thor_resnet18",
        "thor_sat_mae_large",
        "thor_sat_vit_large",
        "thor_sat_vit_large_rgb",
        "thor_scale_vit_large",
        "thor_scale_vit_large_rgb",
        "thor_vit_base",
        "thor_vit_base_patch",
        "thor_vit_base_patch_v1",
        "thor_vit_base_plain",
        "thor_vit_conv_base",
        "thor_vit_conv_small",
        "thor_vit_large",
        "thor_vit_small",
        "thor_vit_small_plain",
        "thor_vit_tiny",
    ],
)
def test_encoder_init(config_name: str) -> None:
    with initialize(version_base=None, config_path="../configs/encoder/"):
        # config is relative to a module
        encoder_config = compose(config_name=config_name)
        encoder = instantiate(encoder_config)
        assert isinstance(encoder, Encoder)


@pytest.mark.parametrize(
    "config_name",
    [
        "croma_joint",
        "croma_optical",
        "croma_sar",
        # "dofa",
        "gfmswin",
        # "prithvi"
        "remoteclip",
        "satlasnet_si",
        #"satlasnet",
        "scalemae",
        "scalemae",
        "spectralgpt",
        "ssl4eo_data2vec",
        "ssl4eo_dino",
        "ssl4eo_mae_optical",
        # "ssl4eo_mae_sar",
        # "ssl4eo_moco",
        # "unet_encoder",
        "thor",
        "thor2",
        "thor_basic_vit_large",
        "thor_basic_vit_large_rgb",
        "thor_mae",
        "thor_mae_base",
        "thor_mae_base_patch",
        "thor_mae_base_patch_v1",
        "thor_mae_large",
        "thor_mae_small",
        "thor_mae_tiny",
        "thor_resnet18",
        "thor_sat_mae_large",
        "thor_sat_vit_large",
        "thor_sat_vit_large_rgb",
        "thor_scale_vit_large",
        "thor_scale_vit_large_rgb",
        "thor_vit_base",
        "thor_vit_base_patch",
        "thor_vit_base_patch_v1",
        "thor_vit_base_plain",
        "thor_vit_conv_base",
        "thor_vit_conv_small",
        "thor_vit_large",
        "thor_vit_small",
        "thor_vit_small_plain",
        "thor_vit_tiny",
    ],
)
def test_encoder_input_shape(config_name: str) -> None:
    with initialize(version_base=None, config_path="../configs/encoder/"):
        # config is relative to a module
        encoder_config = compose(config_name=config_name)
        encoder = instantiate(encoder_config)

        # fake data
        B, T = 2, 1
        data = {}
        for modality, bands in encoder.input_bands.items():
            n_bands = len(bands)
            H = W = encoder.input_size
            if encoder.multi_temporal:
                data[modality] = torch.randn(B, n_bands, T, H, W)
            else:
                data[modality] = torch.randn(B, n_bands, H, W)

