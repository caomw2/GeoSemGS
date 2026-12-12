#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import torch.nn.functional as F
from torch.autograd import Variable
import math
import numpy as np
from math import exp
from scipy.stats.qmc import Sobol

from utils.point_utils import get_image_coor_from_world_points2
from utils.general_utils import build_scaling_rotation, build_rotation


def normalize(input, mean=None, std=None):
    input_mean = torch.mean(input, dim=1, keepdim=True) if mean is None else mean
    input_std = torch.std(input, dim=1, keepdim=True) if std is None else std
    return (input - input_mean) / (input_std + 1e-2*torch.std(input.reshape(-1)))


def margin_l2_loss(network_output, gt, margin, return_mask=False):
    mask = (network_output - gt).abs() > margin
    if not return_mask:
        return ((network_output - gt)[mask] ** 2).mean()
    else:
        return ((network_output - gt)[mask] ** 2).mean(), mask
    

def margin_l1_loss(network_output, gt, margin, return_mask=False):
    mask = (network_output - gt).abs() > margin
    if not return_mask:
        return ((network_output - gt)[mask].abs()).mean()
    else:
        return ((network_output - gt)[mask].abs()).mean(), mask
    

def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def smooth_loss(disp, img):
    grad_disp_x = torch.abs(disp[:,1:-1, :-2] + disp[:,1:-1,2:] - 2 * disp[:,1:-1,1:-1])
    grad_disp_y = torch.abs(disp[:,:-2, 1:-1] + disp[:,2:,1:-1] - 2 * disp[:,1:-1,1:-1])
    grad_img_x = torch.mean(torch.abs(img[:, 1:-1, :-2] - img[:, 1:-1, 2:]), 0, keepdim=True) * 0.5
    grad_img_y = torch.mean(torch.abs(img[:, :-2, 1:-1] - img[:, 2:, 1:-1]), 0, keepdim=True) * 0.5
    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


def get_fea_loss(fea1, fea2):
    #c h w
    gathered_norm1 = fea1.norm(dim=0, keepdim=True)
    gathered_norm2 = fea2.norm(dim=0, keepdim=True)

    corr = (fea1 * fea2).sum(dim=0, keepdim=True) \
               / gathered_norm1.clamp(min=1e-9) / gathered_norm2.clamp(min=1e-9)
    corr = corr.squeeze()
    corr_loss = (1 - corr).abs()
    diff_mask = (corr_loss < 0.5).float()
    sample_loss = (corr_loss * diff_mask).mean()
    return sample_loss


def get_disk_fea_loss(fea1, fea2):
    gathered_norm1 = fea1.norm(dim=0, keepdim=True)
    gathered_norm2 = fea2.norm(dim=0, keepdim=True)

    corr = (fea1 * fea2).sum(dim=0, keepdim=True) \
               / gathered_norm1.clamp(min=1e-9) / gathered_norm2.clamp(min=1e-9)
    corr = corr.squeeze()
    corr_loss = (1 - corr).abs()
    return corr_loss


def generate_binary_mask(n, k, device, n_views=3):
    mask = torch.zeros(n, dtype=torch.int, device=device)

    indices = torch.randperm(n, device=device)[:k]
    mask[indices] = 1
    mask_sig = mask.clone() > 0.5
    mask = mask[None].repeat(n_views, 1).reshape(-1) > 0.5

    return mask, mask_sig


def generate_2d_grid(device, k=2.12, n=7):
    linspace = torch.linspace(-k, k, n, device=device)
    x, y = torch.meshgrid(linspace, linspace, indexing='ij')
    grid = torch.stack([x, y], dim=-1).view(-1, 2)
    return grid[None] # 1 k^2 2


def get_disk_reg_loss(gaussians, view_ref, view_src, surf_normal, mask, patch_num=7, n_views=3):
    sample_num = patch_num**2
    rand_mask, mask_sig = generate_binary_mask(n=mask.shape[0]//n_views, k=1024*10, n_views=n_views, device=mask.device)
    mask = torch.logical_and(rand_mask, mask)
    scales = gaussians.get_scaling[mask] # n 2
    scales = torch.cat([scales, 0*torch.ones_like(scales[:,:1])], dim=-1) # n 3
    gs_rotation = build_rotation(gaussians.get_rotation[mask]) # n 3 3
    gs_normal = torch.nn.functional.normalize(gs_rotation[:, :, 2], p=2.0, dim=-1, eps=1e-12, out=None) # n 3
    rend_normal = surf_normal.reshape(3, -1).permute(1, 0)[mask_sig] # n 3
    normal_error = (1 - (rend_normal * gs_normal).sum(dim=-1)).mean()

    L = build_scaling_rotation(scales, gaussians._rotation[mask]) # R S, n 3 3
    L = L[:, None, :, :] # n 1 3 3

    sample_points2d = generate_2d_grid(scales.device, n=patch_num) # 1 k^2 2
    assert sample_points2d.shape[1] == sample_num
    sample_points3d = torch.cat([sample_points2d, torch.zeros_like(sample_points2d[:, :, :1])], dim=-1) # 1 k^2 3

    mean = gaussians._xyz[mask][:, None] # n 1 3

    samples = torch.matmul(L, sample_points3d[:, :, :, None]) # n k^2 1 3
    samples = samples.squeeze(-1) + mean # n k^2 3
    samples = samples.reshape(-1, 3) # n*k^2 3

    coor, _, _ = get_image_coor_from_world_points2(samples, view_ref, mode="scale") # 2 n
    coor = coor.permute(1, 0)[None, None] # 1 1 n 2

    _, h, w = view_ref.original_image.cuda().shape

    coor_src, _, _ = get_image_coor_from_world_points2(samples, view_src, mode="scale") # 2 n
    coor_src = coor_src.permute(1, 0)[None, None] # 1 1 n 2

    ref_fea = view_ref.feature
    src_fea = view_src.feature

    proj_ref = F.grid_sample(ref_fea, coor, mode='bilinear', padding_mode='zeros',
                                              align_corners=False).squeeze() # 1 8 1 n
    proj_ref = proj_ref.reshape(8, -1)

    proj_src = F.grid_sample(src_fea, coor_src, mode='bilinear', padding_mode='zeros',
                                              align_corners=False).squeeze() # 1 8 1 n
    proj_src = proj_src.reshape(8, -1)

    loss = get_disk_fea_loss(proj_ref, proj_src)
    loss = loss.reshape(-1, sample_num).mean(dim=-1)

    return loss[loss < 0.5].mean() + normal_error


def get_view_idx(views, name):
    for idx, view in enumerate(views):
        if view.image_name == name:
            return idx


def get_lightweight_normal_guided_constraint(
    gaussians, 
    mask, 
    surface_normals,  
    xyz,
    viewpoint_cam,          
    lambda_dir,
    lambda_scale,
    grid_size=4,
):
    para=get_camera_params(viewpoint_cam)

    valid_xyz = xyz[mask]
    if surface_normals.dim() == 3:  # H x W x 3
        para = get_camera_params(viewpoint_cam)
        valid_normals = sample_normals_from_image(surface_normals, valid_xyz, para)  # [N, 3]
    else:
        valid_normals = surface_normals[mask]  # N 3

    # 1. Direction constraint.
    gs_rotation = build_rotation(gaussians.get_rotation[mask])
    gs_scaling = gaussians.get_scaling[mask].float()
    rot_2d = gs_rotation[:, :, :2]
    scale_weights = 1.0 / (gs_scaling + 1e-6)
    normal_dir = torch.bmm(rot_2d, scale_weights.unsqueeze(-1)).squeeze(-1)
    normal_dir = F.normalize(normal_dir, p=2, dim=-1)

    valid_normals = F.normalize(valid_normals, p=2, dim=-1)

    cos_sim = (normal_dir * valid_normals).sum(-1).abs()
    direction_loss = F.smooth_l1_loss(cos_sim, torch.ones_like(cos_sim))

    # 2. Local scale constraint, estimated on a coarse voxel grid.
    with torch.no_grad():
        xyz_min = valid_xyz.min(dim=0)[0]
        xyz_max = valid_xyz.max(dim=0)[0]

        normalized_xyz = (valid_xyz - xyz_min) / (xyz_max - xyz_min + 1e-6) * grid_size
        grid_indices = normalized_xyz.long().clamp(0, grid_size - 1)

        grid_key = (
            grid_indices[:, 0] * grid_size * grid_size +
            grid_indices[:, 1] * grid_size +
            grid_indices[:, 2]
        )
        unique_grids = torch.unique(grid_key)

        target_local_scale = torch.zeros_like(gs_scaling[:, 0])

        for g in unique_grids:
            cell_mask = (grid_key == g)
            count = cell_mask.sum()

            if count <= 1:
                target_local_scale[cell_mask] = gs_scaling[cell_mask].mean(-1)
                continue

            local_scale_mean = gs_scaling[cell_mask].mean(-1).mean()

            normals_cell = valid_normals[cell_mask]
            curvature = normals_cell.var(dim=0).sum()

            adjust = torch.clamp(1.0 - curvature, 0.85, 1.15)

            target_local_scale[cell_mask] = local_scale_mean * adjust

    current_scale_mean = gs_scaling.mean(-1)

    scale_loss = F.mse_loss(current_scale_mean, target_local_scale)

    return lambda_dir * direction_loss + lambda_scale * scale_loss


def sample_normals_from_image(image_normals, xyz, camera_params):
    if image_normals.shape[0] == 3:  # CHW layout
        image_normals = image_normals.permute(1, 2, 0)
    H, W, _ = image_normals.shape
    fx, fy, cx, cy = camera_params['fx'], camera_params['fy'], camera_params['cx'], camera_params['cy']
    R, T = camera_params['w2c_R'], camera_params['w2c_T']

    xyz_cam = (xyz @ R.T) + T  # [N, 3]
    Xc, Yc, Zc = xyz_cam[:,0], xyz_cam[:,1], xyz_cam[:,2]

    # project to pixel
    u = (fx * (Xc / (Zc + 1e-6)) + cx).long().clamp(0, W-1)
    v = (fy * (Yc / (Zc + 1e-6)) + cy).long().clamp(0, H-1)

    normals = image_normals[v, u, :]  # [N, 3]

    return torch.nn.functional.normalize(normals, p=2, dim=-1)


def TVLoss(network_output, pred_output, edge_margin=1e-2, margin=1e-4):
    """Total variation loss for a 2D image. input is expected to be of shape (channel, h, w)"""
    h_diff = torch.max((network_output[:, 1:, :] - network_output[:, :-1, :]).abs() - margin,
                       torch.zeros_like(network_output[:, 1:, :])) * ((pred_output[:, 1:, :] - pred_output[:, :-1, :]).abs() < edge_margin).float()
    w_diff = torch.max((network_output[:, :, 1:] - network_output[:, :, :-1]).abs() - margin,
                       torch.zeros_like(network_output[:, :, 1:])) * ((pred_output[:, :, 1:] - pred_output[:, :, :-1]).abs() < edge_margin).float()
    return torch.mean(h_diff) + torch.mean(w_diff)


def get_tv_loss(gt_image: torch.Tensor, prediction: torch.Tensor, pad: int = 1, step: int = 1) -> torch.Tensor:
    if pad > 1:
        gt_image = F.avg_pool2d(gt_image, pad, pad)
        prediction = F.avg_pool2d(prediction, pad, pad)
    rgb_grad_h = torch.exp(-(gt_image[:, 1:, :] - gt_image[:, :-1, :]).abs().mean(dim=0, keepdim=True)) 
    rgb_grad_w = torch.exp(-(gt_image[:, :, 1:] - gt_image[:, :, :-1]).abs().mean(dim=0, keepdim=True))  
    tv_h = torch.pow(prediction[:, 1:, :] - prediction[:, :-1, :], 2)  
    tv_w = torch.pow(prediction[:, :, 1:] - prediction[:, :, :-1], 2)  
    tv_loss = (tv_h * rgb_grad_h).mean() + (tv_w * rgb_grad_w).mean()
    if step > 1:
        for s in range(2, step + 1):
            rgb_grad_h = torch.exp(-(gt_image[:, s:, :] - gt_image[:, :-s, :]).abs().mean(dim=0, keepdim=True))  
            rgb_grad_w = torch.exp(-(gt_image[:, :, s:] - gt_image[:, :, :-s]).abs().mean(dim=0, keepdim=True))  
            tv_h = torch.pow(prediction[:, s:, :] - prediction[:, :-s, :], 2)  
            tv_w = torch.pow(prediction[:, :, s:] - prediction[:, :, :-s], 2) 
            tv_loss += (tv_h * rgb_grad_h).mean() + (tv_w * rgb_grad_w).mean()
    return tv_loss


def get_disk_reg_loss_new(gaussians, view_ref, view_src, surf_normal, mask, patch_num=8, n_views=3, lambda_hess=0.01):
    sample_num = patch_num**2
    rand_mask, mask_sig = generate_binary_mask(n=mask.shape[0]//n_views, k=1024*10, n_views=n_views, device=mask.device)
    mask = torch.logical_and(rand_mask, mask)
    scales = gaussians.get_scaling[mask].float()
    scales = torch.cat([scales, torch.zeros_like(scales[:,:1])], dim=-1)
    gs_rotation = build_rotation(gaussians.get_rotation[mask]) # n 3 3
    gs_normal = torch.nn.functional.normalize(gs_rotation[:, :, 2], p=2.0, dim=-1, eps=1e-12, out=None) # n 3
    rend_normal = surf_normal.reshape(3, -1).permute(1, 0)[mask_sig] # n 3
    normal_error = (1 - (rend_normal * gs_normal).sum(dim=-1)).mean()
    L = build_scaling_rotation(scales, gaussians._rotation[mask])  # R S, n 3 3
    L = L[:, None, :, :].float()

    # Sobol sampling within each disk
    sobol_engine = Sobol(d=2, scramble=True)
    uv = torch.tensor(sobol_engine.random(sample_num), device=scales.device, dtype=torch.float32)
    r = torch.sqrt(uv[:, 0])
    theta = 2 * math.pi * uv[:, 1]
    sample_points2d = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)  # [sample_num, 2]
    sample_points3d = torch.cat([sample_points2d, torch.zeros_like(sample_points2d[:, :1])], dim=-1)  # [sample_num, 3]
    sample_points3d = sample_points3d[None].float()  # [1, sample_num, 3]

    mean = gaussians._xyz[mask][:, None].float()

    samples = torch.matmul(L, sample_points3d[:, :, :, None]).squeeze(-1) + mean

    f = samples[:, :, 0]  # x coordinate as a proxy for the local patch
    # hessian approximated by second order finite differences
    hess_xx = f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]  # n (sample_num-2)
    L_hess = (hess_xx ** 2).mean()

    total_loss = lambda_hess * L_hess +normal_error
    return total_loss


def get_camera_params(cam):
    H = cam.image_height
    W = cam.image_width

    fx = W / (2 * torch.tan(torch.tensor(cam.FoVx)))
    fy = H / (2 * torch.tan(torch.tensor(cam.FoVy)))

    cx = W / 2
    cy = H / 2

    # world to camera rotation and translation
    if hasattr(cam, 'w2c') and cam.w2c.shape == (4,4):
        R = cam.w2c[:3,:3]
        T = cam.w2c[:3,3]
    elif hasattr(cam, 'world_view_transform'):
        R = cam.world_view_transform[:3,:3]
        T = cam.world_view_transform[:3,3]
    else:
        raise ValueError("Camera class missing w2c or world_view_transform")

    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "w2c_R": R,
        "w2c_T": T
    }


def depth_distortion_loss(alphas: torch.Tensor, depths: torch.Tensor) -> torch.Tensor:
    """O(N log N) depth distortion loss for a single ray."""
    N = alphas.shape[0]
    if N <= 1:
        return torch.zeros((), device=alphas.device, dtype=alphas.dtype)

    sorted_depths, indices = torch.sort(depths)
    sorted_alphas = alphas[indices]

    # prefixes[j] = sum_{i < j} alpha_i
    cumsum = torch.cumsum(sorted_alphas, dim=0)
    prefixes = F.pad(cumsum[:-1], (1, 0))

    total_alpha = cumsum[-1]

    sum_dj = torch.sum(sorted_alphas * sorted_depths * prefixes)
    sum_di = torch.sum(sorted_alphas * sorted_depths * (total_alpha - cumsum))

    ld = 2 * (sum_dj - sum_di)
    return ld


def get_disk_reg_loss_new_2d_hessian(gaussians, view_ref, view_src, surf_normal, mask, patch_num=8, n_views=3, lambda_hess=0.01):
    sample_num = patch_num**2
    rand_mask, mask_sig = generate_binary_mask(n=mask.shape[0] // n_views, k=1024 * 10, n_views=n_views, device=mask.device)
    mask = torch.logical_and(rand_mask, mask)
    scales = gaussians.get_scaling[mask].float()
    scales = torch.cat([scales, torch.zeros_like(scales[:, :1])], dim=-1)  # n 3
    gs_rotation = build_rotation(gaussians.get_rotation[mask])  # n 3 3
    gs_normal = torch.nn.functional.normalize(gs_rotation[:, :, 2], p=2.0, dim=-1, eps=1e-12, out=None)  # n 3
    rend_normal = surf_normal.reshape(3, -1).permute(1, 0)[mask_sig]  # n 3
    normal_error = (1 - (rend_normal * gs_normal).sum(dim=-1)).mean()

    # build the 3D transformation matrix
    L = build_scaling_rotation(scales, gaussians._rotation[mask])  # n 3 3
    L = L[:, None, :, :].float()  # n 1 3 3

    # Sobol sampling on each disk
    sobol_engine = Sobol(d=2, scramble=True)
    uv = torch.tensor(sobol_engine.random(sample_num), device=scales.device, dtype=torch.float32)
    r = torch.sqrt(uv[:, 0])
    theta = 2 * math.pi * uv[:, 1]
    sample_points2d = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)  # [sample_num, 2]
    sample_points3d = torch.cat([sample_points2d, torch.zeros_like(sample_points2d[:, :1])], dim=-1)  # [sample_num, 3]
    sample_points3d = sample_points3d[None].float()  # [1, sample_num, 3]

    mean = gaussians._xyz[mask][:, None].float()  # n 1 3
    samples_3d = torch.matmul(L, sample_points3d[:, :, :, None]).squeeze(-1) + mean  # n sample_num 3
    samples_flat = samples_3d.reshape(-1, 3)  # n*sample_num 3

    # project sampled points to the reference view
    coor, _, _ = get_image_coor_from_world_points2(samples_flat, view_ref, mode="scale")  # 2 (n*sample_num)
    coor = coor.permute(1, 0).reshape(-1, sample_num, 2)  # n sample_num 2

    # hessian loss in the projected 2D image space
    f = coor[:, :, 0]  # n sample_num
    hess_xx = f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]  # n (sample_num-2)
    L_hess = (hess_xx ** 2).mean()

    return normal_error + lambda_hess * L_hess


def depths_to_points(view, depthmap):
    """Comes from 2DGS."""
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    ndc2pix = torch.tensor([
        [W / 2, 0, 0, (W) / 2],
        [0, H / 2, 0, (H) / 2],
        [0, 0, 0, 1]]).float().cuda().T
    projection_matrix = c2w.T @ view.full_proj_transform
    intrins = (projection_matrix @ ndc2pix)[:3,:3].T
    
    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float(), torch.arange(H, device='cuda').float(), indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1).reshape(-1, 3)
    rays_d = points @ intrins.inverse().T @ c2w[:3,:3].T
    rays_o = c2w[:3,3]
    points = depthmap.reshape(-1, 1) * rays_d + rays_o
    return points


def depth2normal_2dgs(view, depth):
    """Comes from 2DGS.

    view: view camera
    depth: depthmap
    """
    points = depths_to_points(view, depth).reshape(*depth.shape[1:], 3)
    output = torch.zeros_like(points)
    dx = torch.cat([points[2:, 1:-1] - points[:-2, 1:-1]], dim=0)
    dy = torch.cat([points[1:-1, 2:] - points[1:-1, :-2]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[1:-1, 1:-1, :] = normal_map
    return output


def depth_normal_consistency_loss(
    depth:torch.Tensor, 
    normal:torch.Tensor,
    camera,
    scale_rendered_normals=False,
    return_normal_maps=False
):
    """normal-depth consistency loss"""
    # normals from the depth map in world space
    normal_from_depth = depth2normal_2dgs(camera, depth)

    # to view space (COLMAP convention)
    normal_from_depth = (normal_from_depth @ camera.world_view_transform[:3,:3]).permute(2, 0, 1)

    if scale_rendered_normals:
        # match the scale of the depth normals
        normal_view = ((normal - normal.mean()) / normal.std()) * normal_from_depth.std() + normal_from_depth.mean()
    else:
        normal_view = normal

    normal_error = (1 - (normal_view * normal_from_depth).sum(dim=0))

    if return_normal_maps:
        return normal_error, normal_view, normal_from_depth    
    return normal_error.mean()


def build_gaussian_knn(xyz, k=16):
    from scipy.spatial import cKDTree
    num_points = xyz.shape[0]
    if num_points <= 1:
        return torch.zeros((num_points, 0), dtype=torch.long, device=xyz.device)
    k = min(int(k), num_points - 1)
    points = xyz.detach().float().cpu().numpy()
    tree = cKDTree(points)
    _, neighbors = tree.query(points, k=k + 1, workers=-1)
    neighbors = np.asarray(neighbors)[:, 1:]
    return torch.from_numpy(neighbors).long().to(xyz.device)


def get_surface_aligned_reg_loss(gaussians, viewpoint_cam, rendered_normal, rendered_alpha,
                                 visibility_filter, knn_idx=None, beta=3.0):
    xyz = gaussians.get_xyz
    rotation = build_rotation(gaussians.get_rotation)
    gaussian_normal = F.normalize(rotation[:, :, 2], p=2, dim=-1, eps=1e-6)

    with torch.no_grad():
        coor, _, depth = get_image_coor_from_world_points2(xyz.detach(), viewpoint_cam, mode="scale")
        valid = (depth > 0) & (coor[0].abs() <= 1) & (coor[1].abs() <= 1)
        if visibility_filter is not None:
            valid = valid & visibility_filter
        grid = coor.permute(1, 0).reshape(1, 1, -1, 2)
        normal_map = F.normalize(rendered_normal.detach(), p=2, dim=0, eps=1e-6)[None]
        sampled_normal = F.grid_sample(normal_map, grid, mode="bilinear",
                                       padding_mode="border", align_corners=True)
        sampled_normal = F.normalize(sampled_normal.reshape(3, -1).permute(1, 0), p=2, dim=-1, eps=1e-6)
        if rendered_alpha is not None:
            sampled_alpha = F.grid_sample(rendered_alpha.detach()[None], grid, mode="bilinear",
                                          padding_mode="zeros", align_corners=True)
            valid = valid & (sampled_alpha.reshape(-1) > 0.05)

    if valid.any():
        cosine = (gaussian_normal[valid] * sampled_normal[valid]).sum(dim=-1).abs()
        direction_loss = F.smooth_l1_loss(cosine, torch.ones_like(cosine))
    else:
        direction_loss = gaussian_normal.sum() * 0.0

    tangential_scale = gaussians.get_scaling[:, :2].mean(dim=-1)
    if knn_idx is None or knn_idx.shape[0] != xyz.shape[0] or knn_idx.shape[1] == 0:
        scale_loss = tangential_scale.sum() * 0.0
    else:
        with torch.no_grad():
            neighbor_normal = gaussian_normal[knn_idx]
            mean_normal = F.normalize(neighbor_normal.mean(dim=1), p=2, dim=-1, eps=1e-6)
            dispersion = ((neighbor_normal - mean_normal[:, None]) ** 2).sum(dim=-1).mean(dim=1)
            weight = torch.exp(-beta * dispersion)
        neighbor_scale = tangential_scale[knn_idx].mean(dim=1)
        scale_loss = (weight * (tangential_scale - neighbor_scale) ** 2).mean()

    return direction_loss, scale_loss
