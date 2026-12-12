import timm
from safetensors.torch import load_file


def get_dinov3_model(local_path="dinov3/snapshots/1/model.safetensors"):
    model = timm.create_model(
        'vit_base_patch16_dinov3.lvd1689m',
        pretrained=False,
        features_only=True,
    )
    state_dict = load_file(local_path)
    model.load_state_dict(state_dict, strict=False)
    model.eval().cuda()

    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    return model, transform
