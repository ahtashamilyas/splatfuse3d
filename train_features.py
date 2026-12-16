"""SAGA contrastive affinity features on top of a trained (frozen) PGSR model."""
import os
from argparse import ArgumentParser
from random import randint

import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import render_features
from scene import Scene
from segmentation import SceneModel, FeatureModel, FEATURE_DIM, feature_file, require_same_ply
from utils.general_utils import safe_state


def smooth(features, neighbours, dropout):
    """Mean of the normalised features of the K nearest Gaussians (a random subset while training)."""
    if neighbours is None:
        return features
    features = F.normalize(features, dim=-1)
    if 0 < dropout < 1:
        K = neighbours.shape[1]
        neighbours = neighbours[:, torch.randperm(K)[:int(K * dropout)]]
    return features[neighbours].mean(dim=1)


def contrastive_loss(rendered, sam_masks, mask_scales, scale_gate, quantile, upper_bound_scale,
                     num_sampled_rays, rfn_weight):
    """The loss of SAGA's train_contrastive_feature.py. rendered: (32,h,w), sam_masks: (N,H,W)."""
    device = rendered.device
    with torch.no_grad():
        mask_scales, order = torch.sort(mask_scales, descending=True)
        sam_masks = sam_masks[order]

        num_scales = 8
        index = torch.randperm(len(mask_scales))[:num_scales]
        padded = torch.zeros(num_scales + 2)
        padded[1:len(index) + 1] = index
        padded[-1] = len(mask_scales) - 1
        padded[0] = -1  # attach a bigger scale
        index = padded.long()
        scales = mask_scales[index]
        if not (mask_scales < upper_bound_scale).any():
            return None   # every mask of this view is as large as the largest in the scene: no smaller scale to sample
        second_big_scale = mask_scales[mask_scales < upper_bound_scale].max()

        rate = num_sampled_rays / (sam_masks.shape[-1] * sam_masks.shape[-2])
        rays = torch.rand(sam_masks.shape[-2], sam_masks.shape[-1]).to(device) < rate
        rays &= sam_masks.sum(dim=0) != 0
        if rays.sum() < 2:
            return None   # too few sampled rays for any pair

        mask_size = sam_masks * sam_masks.sum(-1).sum(-1)[:, None, None]
        mean_size = (mask_size.sum(dim=0) / (sam_masks.sum(dim=0) + 1e-9))[rays]
        pair_size = mean_size[None] * mean_size[:, None]
        biggest = pair_size.max()
        pair_size[pair_size == 0] = 1e10
        weight = torch.clamp(biggest / pair_size, 1.0, None)
        weight = (weight - weight.min()) / (weight.max() - weight.min()).clamp(min=1e-9) * 9. + 1.

        sampled_masks = sam_masks[:, rays]
        gt_corrs = []
        scales[0] = upper_bound_scale + upper_bound_scale * torch.rand(1)[0]
        for i, si in enumerate(index):
            upper = scales[i] >= upper_bound_scale
            if si != len(mask_scales) - 1 and not upper:
                scales[i] -= (scales[i] - mask_scales[si + 1]) * torch.rand(1)[0]
            elif upper:
                scales[i] -= (scales[i] - second_big_scale) * torch.rand(1)[0]
            else:
                scales[i] -= scales[i] * torch.rand(1)[0]

            if not upper:
                gt = torch.zeros_like(sampled_masks)
                gt[:si + 1] = sampled_masks[:si + 1]
                for j in range(si, -1, -1):
                    gt[j] = torch.logical_and(torch.logical_not(gt[j + 1:].any(dim=0)), gt[j])
                gt[si + 1:] = sampled_masks[si + 1:]
            else:
                gt = sampled_masks
            corr_gt = torch.einsum('nh,nj->hj', gt, gt)
            corr_gt[corr_gt != 0] = 1
            gt_corrs.append(corr_gt)
        gt_corrs = torch.stack(gt_corrs)
        scales = quantile(scales)

    norm = rendered.norm(dim=0, p=2).mean()
    rendered = F.interpolate(rendered[None], sam_masks.shape[-2:], mode='bilinear')[0]
    gates = scale_gate(scales[:, None])
    features = (rendered[None] * gates[:, :, None, None])[:, :, rays]
    features = F.normalize(features.permute(0, 2, 1), dim=-1)
    corr = torch.einsum('nhc,njc->nhj', features, features)

    diagonal = torch.eye(corr.shape[1], dtype=bool, device=device)
    votes = gt_corrs.sum(dim=0)
    negative = votes == 0
    positive = votes == len(gt_corrs)
    inconsistent = ~(negative | positive)
    sampled_num = inconsistent.count_nonzero() / 2
    random = torch.rand_like(votes)

    use_pos = (positive & (random < sampled_num / positive.count_nonzero())) \
        | torch.any((corr < 0.75) & (gt_corrs == 1), dim=0) | inconsistent
    use_pos = torch.triu(use_pos & ~diagonal)
    use_neg = (negative & (random < sampled_num / negative.count_nonzero())) \
        | torch.any((corr > 0.5) & (gt_corrs == 0), dim=0) | inconsistent
    use_neg = torch.triu(use_neg & ~diagonal)

    weight = weight[None]
    return (-weight[:, use_pos] * gt_corrs[:, use_pos] * corr[:, use_pos]).mean() \
        + (weight[:, use_neg] * (1 - gt_corrs[:, use_neg]) * torch.relu(corr[:, use_neg])).mean() \
        + rfn_weight * (1 - norm) ** 2


def train(dataset, pipe, args):
    gaussians = SceneModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    cameras = scene.getTrainCameras()

    stamp = os.path.join(dataset.source_path, "mask_scales", "ply.sha256")
    recorded = open(stamp).read() if os.path.exists(stamp) else None
    require_same_ply(recorded, gaussians.ply_sha256, "mask_scales/", "Run get_scale.py for this model and iteration.")

    def load(folder, view):
        return torch.load(os.path.join(dataset.source_path, folder, view.image_name + ".pt"), map_location="cpu")

    masks = {v.image_name: load("sam_masks", v) for v in cameras}
    scales = {v.image_name: load("mask_scales", v) for v in cameras}
    all_scales = torch.cat(list(scales.values()))
    upper_bound_scale = all_scales.max().item()
    transformer = QuantileTransformer(output_distribution="uniform").fit(all_scales.numpy().reshape(-1, 1))

    def quantile(s):
        return torch.tensor(transformer.transform(s.cpu().numpy().reshape(-1, 1)),
                            dtype=torch.float32, device=s.device).reshape(-1)

    features = torch.nn.Parameter(torch.randn(gaussians.get_xyz.shape[0], FEATURE_DIM, device="cuda") * 1e-2)
    model = FeatureModel(gaussians)
    model.attach(features)
    scale_gate = torch.nn.Sequential(torch.nn.Linear(1, FEATURE_DIM), torch.nn.Sigmoid()).cuda()
    optimizer = torch.optim.Adam([features, *scale_gate.parameters()], lr=args.feature_lr, eps=1e-15)

    neighbours = None
    if args.smooth_K > 1:
        xyz = gaussians.get_xyz.detach().cpu().numpy()
        neighbours = torch.from_numpy(cKDTree(xyz).query(xyz, k=args.smooth_K, workers=-1)[1]).cuda()   # (N,K), each point first

    background = torch.full((FEATURE_DIM,), float(dataset.white_background), device="cuda")
    stack = []
    progress = tqdm(range(1, args.iterations + 1), desc="Affinity features")
    for iteration in progress:
        if not stack:
            stack = cameras.copy()
        view = stack.pop(randint(0, len(stack) - 1))
        point_features = F.normalize(smooth(features, neighbours, 0.5), dim=1, eps=1e-9)
        rendered = render_features(view, model, pipe, background, point_features)["render"]
        loss = contrastive_loss(rendered, masks[view.image_name].cuda().float(), scales[view.image_name].cuda(),
                                scale_gate, quantile, upper_bound_scale, args.num_sampled_rays, args.rfn)
        if loss is None:   # degenerate view, see contrastive_loss
            continue
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if iteration % 10 == 0:
            progress.set_postfix(loss=f"{loss.item():.3f}")

    path = feature_file(dataset.model_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with torch.no_grad():
        torch.save({"features": smooth(features, neighbours, -1).detach().cpu(),
                    "scale_gate": scale_gate.state_dict(),
                    "scene_iteration": scene.loaded_iter,
                    "ply_sha256": gaussians.ply_sha256}, path)
    print("Saved", path)


if __name__ == "__main__":
    parser = ArgumentParser(description="Train SAGA affinity features")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int, help="PGSR iteration to segment")
    parser.add_argument("--feature_iterations", default=10_000, type=int)
    parser.add_argument("--affinity_lr", default=0.0025, type=float)
    parser.add_argument("--num_sampled_rays", default=1000, type=int)
    parser.add_argument("--smooth_K", default=16, type=int)
    parser.add_argument("--rfn", default=1.0, type=float)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    # cfg_args comes from the PGSR run, so keep these names apart from PGSR's own options
    args.iterations, args.feature_lr = args.feature_iterations, args.affinity_lr
    safe_state(args.quiet)
    train(model.extract(args), pipeline.extract(args), args)
