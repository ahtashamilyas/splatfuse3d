"""Write the selected object (from gui.py or segment_text.py) as its own Gaussian .ply."""
import os
from argparse import ArgumentParser

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from segmentation import SceneModel, feature_file, require_same_ply, scene_ply

def largest_cluster(xyz, factor):
    """bool (N,): the biggest group of points chained together by gaps of at most `factor` x the 90th-percentile neighbour distance.
    Drops floaters and stray Gaussians that were selected far from the object."""
    tree = cKDTree(xyz)
    radius = factor * float(np.percentile(tree.query(xyz, k=2)[0][:, 1], 90))
    pairs = tree.query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz),) * 2)
    _, label = connected_components(graph, directed=False)
    return label == np.bincount(label).argmax()


def report(xyz):
    """Where the object sits and how much of it lies far from its core (floaters would pull the pivot away)."""
    centre = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - centre, axis=1)
    far = int((dist > 6 * np.median(dist)).sum())
    print(f"centre {np.round(centre, 3).tolist()} ({np.linalg.norm(centre):.2f} from the world origin), "
          f"size {np.round(xyz.max(0) - xyz.min(0), 3).tolist()}, {far} Gaussians far from the core (use --clean)")


if __name__ == "__main__":
    parser = ArgumentParser(description="Export a segmented object")
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("--mask", required=True, help="segmentation_res/<name>.pt saved by gui.py")
    parser.add_argument("--out", default="object.ply")
    parser.add_argument("--instance", type=int, help="export only this instance of a segment_text.py selection (0 = best score)")
    parser.add_argument("--clean", action="store_true", help="keep only the main connected cluster (removes stray Gaussians)")
    parser.add_argument("--center", action="store_true", help="move the object so its centre is the origin of the file (pivot)")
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
    if args.clean:
        keep = largest_cluster(gaussians.get_xyz.detach().cpu().numpy()[mask.numpy()], 3.0)
        print(f"--clean removed {int((~keep).sum())} of {len(keep)} Gaussians")
        selected = torch.nonzero(mask).squeeze(1)
        mask = torch.zeros_like(mask)
        mask[selected[torch.from_numpy(keep)]] = True
    gaussians.segment(mask.to(gaussians.get_xyz.device))
    xyz = gaussians.get_xyz.detach().cpu().numpy()
    report(xyz)
    if args.center:
        gaussians._xyz.data -= torch.from_numpy(np.median(xyz, axis=0)).to(gaussians._xyz.device, gaussians._xyz.dtype)
    gaussians.save_ply(os.path.abspath(args.out))
    print(f"{int(mask.sum())} Gaussians -> {args.out}")
