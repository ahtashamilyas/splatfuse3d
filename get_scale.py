"""3D size of every SAM mask, measured with PGSR's plane depth (replaces SAGA's depth rasterizer)."""
import os
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel
from segmentation import file_sha256, scene_ply


def mask_scales(points, depth, masks):
    """points (H,W,3) in camera space, depth (H,W), masks (N,H',W') -> (N,)"""
    masks = masks.to(depth.device)   # masks come from disk on the CPU; depth and rays are on the GPU
    valid = torch.isfinite(depth) & (depth > 0)
    # plane depth can explode on grazing planes / empty pixels; keep those out of the std
    if valid.any():
        valid &= depth < 10 * depth[valid].median()
    masks = F.interpolate(masks[:, None].float(), size=depth.shape, mode="bilinear", align_corners=False)
    kernel = torch.ones(1, 1, 3, 3, device=masks.device)
    scales = torch.zeros(len(masks))
    for i in range(len(masks)):
        inside = (F.conv2d(masks[i:i + 1], kernel, padding=1)[0, 0] >= 5) & valid   # eroded mask
        if inside.sum() > 1:
            scales[i] = (points[inside].std(dim=0) * 2).norm().item()
    return scales


@torch.no_grad()
def main(dataset, pipe, iteration):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    background = torch.zeros(3, device="cuda")
    out_dir = os.path.join(dataset.source_path, "mask_scales")
    os.makedirs(out_dir, exist_ok=True)
    stamp = os.path.join(out_dir, "ply.sha256")
    if os.path.exists(stamp):
        os.remove(stamp)   # written again only after every view is done

    for view in tqdm(scene.getTrainCameras()):
        depth = render(view, gaussians, pipe, background, return_depth_normal=False)["plane_depth"].squeeze()
        points = view.get_rays() * depth[..., None]
        masks = torch.load(os.path.join(dataset.source_path, "sam_masks", view.image_name + ".pt"))
        torch.save(mask_scales(points, depth, masks),
                   os.path.join(out_dir, view.image_name + ".pt"))
    with open(stamp, "w") as f:
        f.write(file_sha256(scene_ply(dataset.model_path, scene.loaded_iter)))


if __name__ == "__main__":
    parser = ArgumentParser(description="Scales for the SAM masks")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    args = get_combined_args(parser)
    main(model.extract(args), pipeline.extract(args), args.iteration)
