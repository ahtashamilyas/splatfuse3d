"""Write the object selected in the GUI as its own Gaussian .ply."""
import os
from argparse import ArgumentParser

import torch

from segmentation import SceneModel, feature_file, require_same_ply, scene_ply

if __name__ == "__main__":
    parser = ArgumentParser(description="Export a segmented object")
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("--mask", required=True, help="segmentation_res/<name>.pt saved by gui.py")
    parser.add_argument("--out", default="object.ply")
    parser.add_argument("--instance", type=int, help="export only this instance of a segment_text.py selection (0 = best score)")
    parser.add_argument("--invert", action="store_true", help="export everything except the object")
    args = parser.parse_args()

    iteration = torch.load(feature_file(args.model_path))["scene_iteration"]
    gaussians = SceneModel(3)
    gaussians.load_ply(scene_ply(args.model_path, iteration))
    saved = torch.load(args.mask)
    require_same_ply(saved["ply_sha256"], gaussians.ply_sha256, args.mask, "Select the object again in gui.py.")
    mask = saved["mask"].bool().cpu()
    if args.instance is not None:
        if "instances" not in saved:
            raise SystemExit(f"{args.mask} has no separate instances (only segment_text.py writes them).")
        if not 0 <= args.instance < len(saved["instances"]):
            raise SystemExit(f"--instance must be 0..{len(saved['instances']) - 1}")
        mask = saved["instances"][args.instance].bool().cpu()
    if args.invert:
        mask = ~mask
    if not mask.any():
        raise SystemExit("Nothing to export: the selection is empty.")
    gaussians.segment(mask.to(gaussians.get_xyz.device))
    gaussians.save_ply(os.path.abspath(args.out))
    print(f"{int(mask.sum())} Gaussians -> {args.out}")
