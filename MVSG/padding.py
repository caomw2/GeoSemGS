import torch


def pad_images_to_32(images):
    # pad H/W up to multiples of 32, return the padded sizes
    height, width = images.shape[-2:]
    pad_h = (32 - height % 32) % 32
    pad_w = (32 - width % 32) % 32
    if pad_h or pad_w:
        images = torch.nn.functional.pad(images, (0, pad_w, 0, pad_h))
    return images, pad_h, pad_w
