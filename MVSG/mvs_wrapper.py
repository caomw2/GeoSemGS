from .convert_gs_to_mvs import *
from .get_mvs_model import get_mvs_model
import torch
import torch.nn.functional as F
import copy
import os
from .get_dinov3 import get_dinov3_model
from .padding import pad_images_to_32

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DINOV3_CKPT = os.path.join(REPO_ROOT, "dinov3", "snapshots", "1", "model.safetensors")
DTU_ROOT = os.path.join(REPO_ROOT, "data", "dtu_sparse")
FEATURE_ALPHA = 0.3


def get_mvs_depth(view_cam, scan=None, dataset_path=None, expected_input_views=3, alpha=FEATURE_ALPHA):
    if len(view_cam) != expected_input_views:
        raise ValueError(
            f"Sparse-view experiment expected exactly {expected_input_views} training "
            f"views, but found {len(view_cam)}. Check the dataset's sparse/0 model."
        )

    mvs_model = get_mvs_model().eval()
    if dataset_path is None and scan:
        dataset_path = os.path.join(DTU_ROOT, scan)
    view_cam = convert_dataset_dtu(view_cam, scan=scan, dataset_path=dataset_path)
    dinov3_model, dinov3_transform = get_dinov3_model(DINOV3_CKPT)
    image_list = []
    proj_mat_list = []

    for view in view_cam:
        image = view.original_image.cuda() # 3 h w
        image_list.append(image)
        proj_mat_list.append(view.proj_mat)

    for i in range(len(view_cam)):
        print('cal {} mvs depth'.format(view_cam[i].image_name))

        image_list_new = copy.deepcopy(image_list)
        ref_image = image_list_new.pop(i)
        image_list_new.insert(0, ref_image)

        images = torch.stack(image_list_new)[None] # 1 n 3 h w
        images, pad_h, pad_w = pad_images_to_32(images)

        proj_mat_new_list = copy.deepcopy(proj_mat_list)
        ref_proj = proj_mat_new_list.pop(i)
        proj_mat_new_list.insert(0, ref_proj)

        proj_matrices = torch.stack(proj_mat_new_list) # n 2 4 4

        stage2_pjmats = proj_matrices.clone()
        stage2_pjmats[:, 1, :2, :] = proj_matrices[:, 1, :2, :] / 2
        stage1_pjmats = proj_matrices.clone()
        stage1_pjmats[:, 1, :2, :] = proj_matrices[:, 1, :2, :] / 4

        proj_matrices_ms = {
            "stage1": stage1_pjmats[None],
            "stage2": stage2_pjmats[None],
            "stage3": proj_matrices[None], # b n 2 4 4
        }

        depth_values = view_cam[i].depth_values[None, :]
        mvs_out_dict = mvs_model(images, proj_matrices_ms, depth_values)
        depth = mvs_out_dict["depth"]

        orig_h = view_cam[i].original_image.shape[1]
        orig_w = view_cam[i].original_image.shape[2]
        depth = depth[..., :orig_h, :orig_w]
        photometric_confidence = mvs_out_dict["photometric_confidence"]

        point = depth2wpoint(depth, K=view_cam[i].K.float(), w2c=view_cam[i].w2c.float(), w=orig_w, h=orig_h)

        channels = mvs_out_dict["ref_fea"].shape[1]
        group = 768 // channels
        with torch.no_grad():
            dino_input = dinov3_transform(
                (images[0, 0].detach().cpu().clamp(0, 1))
            ).unsqueeze(0).cuda() # 1 3 h w

            dino_outs = dinov3_model(dino_input)
            dino_fea = dino_outs[-1] # last layer, 1 c h w
            dino_fea_aligned = F.interpolate(
                dino_fea, size=mvs_out_dict["ref_fea"].shape[-2:], mode='bilinear', align_corners=False
            )
            dino_grouped = dino_fea_aligned.view(1, channels, group, *dino_fea_aligned.shape[2:])
            dino_mapped = dino_grouped.mean(2) # 1 channels h w

        ref_fea_fused = (1 - alpha) * mvs_out_dict["ref_fea"] + alpha * dino_mapped

        setattr(view_cam[i], 'depth', depth)
        setattr(view_cam[i], 'photometric_confidence', photometric_confidence)
        setattr(view_cam[i], 'points', point)

        ref_fea = ref_fea_fused[..., :orig_h, :orig_w]
        setattr(view_cam[i], 'feature', ref_fea)
        print('mvs_features dim is {}'.format(view_cam[i].feature.shape))

    return view_cam
