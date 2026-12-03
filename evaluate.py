"""PSNR / SSIM and side-by-side renders (render | photo) for a PGSR model.

Works on the output folder of this project and of original PGSR, so both can be compared.
Held-out numbers need training with --eval.
"""
import json
import os
from argparse import ArgumentParser

import torch
import torchvision
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.loss_utils import ssim


@torch.no_grad()
def main(dataset, pipe, iteration):
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    background = torch.full((3,), float(dataset.white_background), device="cuda")
    train = scene.getTrainCameras()
    # a few training views, the same ones on every run (cameras are loaded unshuffled)
    sets = {"test": scene.getTestCameras(),
            "train": [train[i] for i in dict.fromkeys(j % len(train) for j in range(5, 30, 5))]}
    if not sets["test"]:
        print("No held-out views (the model was trained without --eval): training views only.")

    out_dir = os.path.join(dataset.model_path, "evaluation", f"iteration_{scene.loaded_iter}")
    results = {"gaussians": gaussians.get_xyz.shape[0]}
    for name, views in sets.items():
        if not views:
            continue
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        per_view = {}
        for view in tqdm(views, desc=name):
            image = render(view, gaussians, pipe, background, return_plane=False,
                           return_depth_normal=False)["render"].clamp(0, 1)
            truth = view.get_image()[0].clamp(0, 1)
            psnr = -10 * torch.log10(((image - truth) ** 2).mean())
            per_view[view.image_name] = {"psnr": psnr.item(), "ssim": ssim(image, truth).item()}
            torchvision.utils.save_image(torch.cat([image, truth], dim=2),
                                         os.path.join(out_dir, name, view.image_name + ".png"))
        mean = {k: sum(v[k] for v in per_view.values()) / len(per_view) for k in ("psnr", "ssim")}
        results[name] = {**mean, "views": per_view}
        print(f"{name}: PSNR {mean['psnr']:.3f}  SSIM {mean['ssim']:.4f}  ({len(per_view)} views)")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("Gaussians:", results["gaussians"], "| saved to", out_dir)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate a PGSR model")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    args = get_combined_args(parser)
    main(model.extract(args), pipeline.extract(args), args.iteration)
