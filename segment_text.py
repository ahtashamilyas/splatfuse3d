"""Text-prompted 3D selection: SAM 3 finds the concept in the images, PGSR geometry and the SAGA features lift it to 3D.

extract_masks.py --text "chair" gives, per training image, the 2D masks SAM 3 found. Here
  1. every mask is lifted to the PGSR Gaussians it covers (projected centre inside the mask, depth equal to the rendered
     plane depth, so occluded Gaussians do not count);
  2. masks of different views that cover the same Gaussians are one instance (two masks of one view never are);
  3. each instance gets its own SAGA feature scale (median 3D size of its masks) and a query per mask in that feature space;
  4. candidates are the Gaussians whose feature is close to a query; a candidate stays only if, in the views that see it,
     it mostly lies inside the instance's masks (--min_support).
The saved file keeps the GUI's format ("mask" = all instances together, so export.py works unchanged) and adds the
separate instances.
"""
import os
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from extract_masks import slug
from gaussian_renderer import render, render_features
from get_scale import mask_scales
from scene import Scene
from segmentation import FEATURE_DIM, FeatureModel, SceneModel, feature_file, require_same_ply
from utils.general_utils import safe_state


# ---- features ---------------------------------------------------------------------------------------------------

def gated(features, gate):
    """(..., 32) features -> unit vectors in the scale-conditioned space, exactly as the GUI compares them."""
    return F.normalize(F.normalize(features, dim=-1, eps=1e-6) * gate, dim=-1)


def at_size(masks, size):
    """bool (N,H,W) -> float (N,h,w), resized the way get_scale.py resizes masks."""
    return F.interpolate(masks[:, None].float(), size=size, mode="bilinear", align_corners=False)[:, 0]


def eroded(masks, size):
    """bool (N,H,W) -> bool (N,h,w): resized and eroded by one pixel, as get_scale.py measures them."""
    kernel = torch.ones(1, 1, 3, 3, device=masks.device)
    return F.conv2d(at_size(masks, size)[:, None], kernel, padding=1)[:, 0] >= 5


def mask_query(view_features, mask, min_pixels):
    """view_features (h,w,32) gated and unit length, mask (h,w) bool -> unit query, or None if the mask is too small."""
    if mask.sum() < min_pixels:
        return None
    return F.normalize(view_features[mask].mean(dim=0), dim=0)


def select(point_features, gate, queries, threshold, chunk=16):
    """bool (N,): Gaussians whose gated feature is within `threshold` cosine of any query."""
    features = gated(point_features, gate)
    best = torch.full((len(features),), -1.0, device=features.device)
    for start in range(0, len(queries), chunk):
        best = torch.maximum(best, (features @ queries[start:start + chunk].T).max(dim=1).values)
    return best > threshold


def fit_quantile(all_scales):
    """The scale normalisation of train_features.py (same transformer, same data)."""
    transformer = QuantileTransformer(output_distribution="uniform").fit(all_scales.numpy().reshape(-1, 1))
    return lambda s: torch.tensor(transformer.transform(s.reshape(-1, 1).cpu().numpy()), dtype=torch.float32).reshape(-1)


# ---- geometry ---------------------------------------------------------------------------------------------------

def project(xyz, world_view, fx, fy, cx, cy, size):
    """Gaussian centres (N,3) -> pixel column u, row v (clamped long), camera depth z, and whether the centre is in frame.
    Same pinhole convention as Camera.get_rays(), which get_scale.py uses to lift pixels."""
    h, w = size
    cam = F.pad(xyz, (0, 1), value=1.0) @ world_view
    z = cam[:, 2]
    zs = z.clamp(min=1e-6)
    u = (cam[:, 0] / zs * fx + cx).round().long()
    v = (cam[:, 1] / zs * fy + cy).round().long()
    inside = (z > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u.clamp(0, w - 1), v.clamp(0, h - 1), z, inside


def visibility(u, v, z, inside, depth, tol):
    """bool (N,): the Gaussian is in frame and its depth is within a relative `tol` of the rendered plane depth."""
    d = depth[v, u]
    return inside & (d > 0) & ((z - d).abs() <= tol * d)   # NaN depth compares False


def overlaps(index_sets, n):
    """IoU between sets of Gaussian indices (list of long tensors, values < n) -> dense (K,K)."""
    index_sets = [s.cpu() for s in index_sets]
    rows = torch.cat([torch.full_like(s, i) for i, s in enumerate(index_sets)])
    incidence = torch.sparse_coo_tensor(torch.stack([rows, torch.cat(index_sets)]),
                                        torch.ones(len(rows)), (len(index_sets), n)).coalesce()
    inter = torch.sparse.mm(incidence, incidence.t()).to_dense()
    size = inter.diagonal()
    return inter / (size[:, None] + size[None] - inter).clamp(min=1)


def associate(iou, view_ids, min_iou):
    """Group masks of different views into instances -> list of lists of mask numbers.

    Masks join in order of decreasing overlap. Two masks of one view are different instances, so a join that would put
    two masks of one view into the same group is refused (this also stops a single mask that covers two neighbours
    from fusing them)."""
    parent = list(range(len(view_ids)))
    views = [{v} for v in view_ids]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = torch.nonzero(torch.triu(iou >= min_iou, diagonal=1)).tolist()
    pairs = sorted(((float(iou[i, j]), i, j) for i, j in pairs if view_ids[i] != view_ids[j]), reverse=True)
    for _, i, j in pairs:
        a, b = find(i), find(j)
        if a != b and not views[a] & views[b]:
            parent[b] = a
            views[a] |= views[b]
    groups = {}
    for i in range(len(view_ids)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def verified(inside_count, visible_count, min_support, keep_unseen=True):
    """bool (N,): in the views that see the Gaussian, at least `min_support` of them put it inside the instance's masks.
    A Gaussian no training view sees (inside an object, say) cannot be checked; it is kept unless keep_unseen is False."""
    return ((visible_count == 0) & keep_unseen) | ((visible_count > 0) & (inside_count >= min_support * visible_count))


# ---- the command --------------------------------------------------------------------------------------------------

@torch.no_grad()
def main(dataset, pipe, args):
    gaussians = SceneModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    cameras = scene.getTrainCameras()
    features = FeatureModel(gaussians)
    features.load(feature_file(dataset.model_path))   # stops if the features belong to another .ply
    scale_gate = torch.nn.Sequential(torch.nn.Linear(1, FEATURE_DIM), torch.nn.Sigmoid()).cuda()
    scale_gate.load_state_dict(torch.load(feature_file(dataset.model_path))["scale_gate"])

    stamp = os.path.join(dataset.source_path, "mask_scales", "ply.sha256")
    require_same_ply(open(stamp).read() if os.path.exists(stamp) else None, gaussians.ply_sha256,
                     "mask_scales/", "Run get_scale.py for this model and iteration.")
    quantile = fit_quantile(torch.cat([torch.load(os.path.join(dataset.source_path, "mask_scales", v.image_name + ".pt"))
                                       for v in cameras]))

    folders, outputs = {}, {}
    for prompt in args.text:
        folders[prompt] = os.path.join(dataset.source_path, "text_masks", slug(prompt))
        outputs[prompt] = os.path.join(args.out_dir, slug(prompt) + ".pt")
        if os.path.exists(outputs[prompt]) and not args.overwrite:
            raise SystemExit(f"{outputs[prompt]} exists. Use --overwrite to replace it.")
        missing = [v.image_name for v in cameras if not os.path.exists(os.path.join(folders[prompt], v.image_name + ".pt"))]
        if missing:
            raise SystemExit(f"{folders[prompt]} has no masks for {missing[0]} (and {len(missing) - 1} more). "
                             f"Run extract_masks.py --text \"{prompt}\" first.")

    xyz = gaussians.get_xyz.detach()
    n = len(xyz)
    zero_bg, zero_feature_bg = torch.zeros(3, device="cuda"), torch.zeros(FEATURE_DIM, device="cuda")

    def geometry(view, depth):
        u, v, z, inside = project(xyz, view.world_view_transform, view.Fx, view.Fy, view.Cx, view.Cy, depth.shape)
        return u, v, visibility(u, v, z, inside, depth, args.depth_tol)

    for prompt, out in outputs.items():
        saved = {v.image_name: torch.load(os.path.join(folders[prompt], v.image_name + ".pt")) for v in cameras}
        if not any(len(s["masks"]) for s in saved.values()):
            raise SystemExit(f"SAM 3 found \"{prompt}\" in none of the training images (try a lower --confidence there).")

        # pass 1: lift every mask to the Gaussians it covers
        depths, node_view, node_mask, node_raw, node_score, node_set = {}, [], [], [], [], []
        for v in tqdm(cameras, desc=f"lifting \"{prompt}\""):
            depth = render(v, gaussians, pipe, zero_bg, return_depth_normal=False)["plane_depth"].squeeze()
            depths[v.image_name] = depth.cpu()
            masks, scores = saved[v.image_name]["masks"].cuda(), saved[v.image_name]["scores"]
            if not len(masks):
                continue
            raw = mask_scales(v.get_rays() * depth[..., None], depth, masks)
            u, row, visible = geometry(v, depth)
            inside = at_size(masks, depth.shape) >= 0.5
            for k in range(len(masks)):
                members = torch.nonzero(visible & inside[k][row, u]).squeeze(1)
                if len(members) >= args.min_gaussians and scores[k] >= args.min_score:
                    node_view.append(v.image_name)
                    node_mask.append(k)
                    node_raw.append(float(raw[k]))
                    node_score.append(float(scores[k]))
                    node_set.append(members)
        if not node_set:
            raise SystemExit(f"No \"{prompt}\" mask covers {args.min_gaussians} visible Gaussians (see --min_gaussians, --depth_tol).")

        # instances = masks of different views that cover the same Gaussians
        groups = associate(overlaps(node_set, n), node_view, args.assoc_iou)
        need = min(args.min_views, len(set(node_view)))
        instances = []   # (nodes, scale)
        for g in groups:
            if len({node_view[i] for i in g}) < need:
                continue
            raw = torch.tensor([node_raw[i] for i in g])
            raw = raw[raw > 0]
            if args.scale >= 0:
                instances.append((g, args.scale))
            elif len(raw):
                instances.append((g, float(quantile(raw).median())))   # each instance in its own size
        if not instances:
            raise SystemExit(f"No \"{prompt}\" instance was seen in {need} views. Lower --min_views or --assoc_iou.")
        print(f"  {len(node_set)} masks lifted, {len(groups)} groups, {len(instances)} seen in >= {need} views with a measurable size")
        gates = [scale_gate(torch.tensor([s], device="cuda")) for _, s in instances]

        # pass 2: per instance, a feature query per mask, and the support of every Gaussian in every view
        queries = [[] for _ in instances]
        inside_count = torch.zeros(len(instances), n, dtype=torch.int16, device="cuda")
        visible_count = torch.zeros(n, dtype=torch.int16, device="cuda")
        for v in tqdm(cameras, desc=f"checking \"{prompt}\""):
            depth = depths[v.image_name].cuda()
            u, row, visible = geometry(v, depth)
            visible_count += visible
            masks = saved[v.image_name]["masks"].cuda()
            here = [[i for i in g if node_view[i] == v.image_name] for g, _ in instances]
            if not any(here):
                continue
            inside = at_size(masks, depth.shape) >= 0.5
            thin = eroded(masks, depth.shape)
            rendered = render_features(v, features, pipe, zero_feature_bg)["render"].permute(1, 2, 0)
            for j, nodes in enumerate(here):
                if not nodes:
                    continue
                union = inside[[node_mask[i] for i in nodes]].any(dim=0)
                inside_count[j] += visible & union[row, u]
                view_features = gated(rendered, gates[j])
                for i in nodes:
                    q = mask_query(view_features, thin[node_mask[i]], args.min_pixels)
                    if q is not None:
                        queries[j].append(q)

        # candidates by feature, kept if the geometry agrees
        found = []
        for j, (g, scale) in enumerate(instances):
            if not queries[j]:
                continue
            candidates = select(features.get_point_features, gates[j], torch.stack(queries[j]), args.threshold)
            keep = candidates & verified(inside_count[j], visible_count, args.min_support, not args.drop_unseen)
            if keep.any():
                score = sum(node_score[i] for i in g) / len(g)
                found.append((score, scale, keep))
                print(f"  instance: {len(g)} masks in {len({node_view[i] for i in g})} views, scale {scale:.3f}, score {score:.2f}, "
                      f"{int(candidates.sum())} candidates -> {int(keep.sum())} Gaussians, {int((keep & (visible_count == 0)).sum())} of them unseen")
        if not found:
            raise SystemExit(f"No Gaussian passed for \"{prompt}\". Lower --threshold or --min_support.")
        found.sort(key=lambda f: -f[0])
        instance_masks = torch.stack([f[2] for f in found]).cpu()
        os.makedirs(args.out_dir, exist_ok=True)
        torch.save({"mask": instance_masks.any(dim=0), "ply_sha256": gaussians.ply_sha256, "instances": instance_masks,
                    "scores": torch.tensor([f[0] for f in found]), "scales": torch.tensor([f[1] for f in found])}, out)
        print(f"\"{prompt}\": {len(found)} instance(s), {int(instance_masks.any(dim=0).sum())}/{n} Gaussians -> {out}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Select Gaussians by text, using SAM 3 masks, PGSR geometry and the SAGA features")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--text", nargs="+", required=True, help="the prompts given to extract_masks.py --text")
    parser.add_argument("--threshold", default=0.75, type=float, help="cosine similarity to a mask query for a candidate")
    parser.add_argument("--scale", default=-1.0, type=float, help="feature scale 0..1 (default -1: each instance's own 3D size)")
    parser.add_argument("--min_views", default=2, type=int, help="views that must contain an instance (at most the number of views with detections)")
    parser.add_argument("--assoc_iou", default=0.25, type=float, help="shared Gaussians (IoU) that make two masks one instance")
    parser.add_argument("--min_support", default=0.5, type=float, help="share of the views seeing a Gaussian that must put it in the masks; 0 turns the check off")
    parser.add_argument("--drop_unseen", action="store_true", help="also drop Gaussians no training view sees (default: keep them)")
    parser.add_argument("--depth_tol", default=0.05, type=float, help="relative depth difference still counted as visible")
    parser.add_argument("--min_gaussians", default=10, type=int, help="visible Gaussians a mask needs to count")
    parser.add_argument("--min_score", default=0.0, type=float, help="SAM 3 score a mask needs to count")
    parser.add_argument("--min_pixels", default=20, type=int)
    parser.add_argument("--out_dir", default="segmentation_res")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    safe_state(args.quiet)
    main(model.extract(args), pipeline.extract(args), args)
