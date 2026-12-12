<div align="center">
<h1>GeoSemGS: Geometry- and Semantics-Guided Gaussian Splatting for Surface Reconstruction from Sparse Views</h1>
</div>

## ☁ Introduction

**GeoSemGS** is a 2D Gaussian Splatting framework for surface reconstruction from sparse input views.
Sparse-view reconstruction is ill-posed: the SfM points are too few to constrain the surface, and
learning-based MVS points alone are not accurate enough to be splatted directly. GeoSemGS addresses
this by injecting two kinds of priors into the Gaussian optimization:

* **Geometric prior.** A pretrained GCMVSNet predicts a dense depth map for every training view. The
  depth map provides surface-aligned initial points, and a homography-based NCC test moves Gaussians
  onto the MVS surface during densification.
* **Semantic prior.** A frozen DINOv3 encoder provides dense patch features for each view. They are
  blended with the MVS features into an 8-channel feature map, splatted together with RGB, and
  supervised by a cosine feature loss, so that semantically consistent regions are optimized jointly.

The mesh is obtained by TSDF fusion of the rendered depth maps.

## ⛏ Installation

```bash
conda create -n geosemgs python=3.8
conda activate geosemgs
pip install -r requirements.txt
```

The rasterizer is a 2DGS-style differentiable surfel rasterizer whose number of output channels is
extended so that RGB and features are splatted together:

```bash
python -m pip install setuptools==69.5.1
pip install submodules/diff-surfel-rasterization
pip install submodules/simple-knn
```

Pretrained GCMVSNet weights (place them under the given path, or change `ckpt_path` in
`MVSG/config.yaml`):

| Model | Path |
| --- | --- |
| GCMVSNet (DTU) | `MVSG/gcmvsnet_dtu.ckpt` |

The semantic prior is produced by a frozen DINOv3 encoder. Download the weights into the project:

```bash
pip install -U huggingface_hub
# ViT-B/16 example, other DINOv3 variants work as well
huggingface-cli download facebook/dinov3-vitb16-pretrain-lvd1689m \
    --local-dir dinov3/snapshots/1
```

The feature extractor expects the checkpoint at

```
dinov3/snapshots/1/model.safetensors
```

It is built with `timm` (`vit_base_patch16_dinov3`) and reads the safetensors checkpoint directly, so
`timm` and `safetensors` are required (both are listed in `requirements.txt`). `dinov3/` is
git-ignored, so the weights stay out of the repository.

## 📦 Data

All scripts resolve dataset paths relative to the repository root, so the following layout is
expected:

```
data
 ├── DTU/            # DTU masks and ground-truth point clouds, used by the evaluation script
 └── dtu_sparse/     # sparse DTU scenes
       └── scan24/
            ├── images/      # selected views
            ├── sparse/0/    # cameras.bin, images.bin, points3D.bin (+ .txt)
            ├── cam_XXXX.txt # K (3 lines), world-to-camera (4 lines), depth min/max (1 line)
            └── pair.txt
```

All dataset paths can be overridden on the command line.

## 🚀 Training

```bash
python train.py \
    -s data/dtu_sparse/scan24 \
    -m checkpoints/dtu_sparse/scan24 \
    -r 2 --depth_ratio 1 --lambda_dist 1000
```

The whole DTU scene list can be launched in one go with `scripts/train_all.py` (edit the GPU list,
scene list, dataset root and output root at the top of the file):

```bash
python scripts/train_all.py
```

## 🧊 Mesh Extraction

```bash
python render.py \
    --iteration 7000 \
    -s data/dtu_sparse/scan24 \
    -m checkpoints/dtu_sparse/scan24 \
    --skip_train --depth_ratio 1.0 \
    --num_cluster 1 --voxel_size 0.004 --sdf_trunc 0.016 --depth_trunc 3.0
```

The fused mesh is written to `<model_path>/train/ours_7000/fuse_post.ply`, and per-view rendered /
ground-truth images to the `renders/` and `gt/` subfolders. Batch version:

```bash
python scripts/render_all.py
```

## 📊 Evaluation

Download the [DTU ground truth](http://roboimagedata.compute.dtu.dk/?page_id=36) (reference point
clouds, `ObsMask`, `Points`) and the scene masks, then point the script at them:

```bash
python scripts/eval_dtu.py \
    --skip_training --skip_rendering \
    --output_path checkpoints/dtu_sparse \
    --dtu data/DTU \
    --DTU data
```

`--dtu` is the directory holding the per-scan masks, `--DTU` the official DTU evaluation data. The
script prints accuracy, completeness and overall Chamfer distance for every scan.

## 📁 Repository Structure

```
GeoSemGS/
 ├── train.py                     # optimization entry point
 ├── render.py                    # rendering + TSDF mesh extraction
 ├── metrics.py                   # PSNR / SSIM / LPIPS
 ├── arguments/                   # ModelParams / OptimizationParams / PipelineParams
 ├── gaussian_renderer/           # RGB + 8-channel feature splatting wrapper
 ├── scene/
 │    ├── gaussian_model.py       # Gaussian model, densification, MVS-guided point update
 │    ├── dataset_readers.py      # COLMAP / Blender scene loading
 │    └── cameras.py
 ├── MVSG/                        # MVS depth prior and DINOv3 semantic features
 │    ├── GCMVSNet/               # MVS network
 │    └── config.yaml
 ├── utils/                       # losses, projection / NCC utilities, mesh utils
 ├── submodules/                  # diff-surfel-rasterization, simple-knn
 └── scripts/
      ├── train_all.py            # batch training on DTU
      ├── render_all.py           # batch mesh extraction
      └── eval_dtu.py             # DTU evaluation
```

## 🙏 Acknowledgements

This code builds on [2DGS](https://github.com/hbb1/2d-gaussian-splatting),
[Sparse2DGS](https://github.com/Wuuu3511/Sparse2DGS), the GCMVSNet MVS network and the DINOv3 encoder. We
sincerely thank the authors for releasing their code and models.
