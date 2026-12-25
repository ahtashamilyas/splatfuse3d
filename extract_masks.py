import json
import os
import re
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

def mask_nms(masks, scores, thresh, side=256):
    """Greedy NMS on mask IoU (bool (N,H,W)) -> indices to keep, best score first.

    SAM's generator suppresses by box IoU, which treats two disjoint thin masks (say two crossing table legs)
    as duplicates because their boxes overlap. Mask IoU, measured on a downscaled copy, does not.
    """
    n = len(masks)
    if n == 0:
        return torch.zeros(0, dtype=torch.long)
    h, w = masks.shape[-2:]
    shrink = min(1.0, side / max(h, w))
    small = torch.nn.functional.interpolate(masks[None].float(), size=(max(1, round(h * shrink)), max(1, round(w * shrink))),
                                            mode="area")[0]
    flat = (small.flatten(1) >= 0.5).float()
    inter = flat @ flat.T
    area = flat.sum(1)
    iou = (inter / (area[:, None] + area[None] - inter).clamp(min=1)).cpu()   # the greedy loop below runs on the CPU
    order = scores.cpu().argsort(descending=True)
    keep, dead = [], torch.zeros(n, dtype=torch.bool)
    for i in order.tolist():
        if dead[i]:
            continue
        keep.append(i)
        dead |= iou[i] > thresh
    return torch.tensor(keep, dtype=torch.long)


def grid_masks(model, state, device, per_side=32, batch=16, iou_thresh=0.88, stability_thresh=0.90,
               nms_thresh=0.7, min_area=100):
    """Everything SAM 3's point head finds in one image (state comes from Sam3Processor.set_image) -> bool (N,H,W)."""
    h, w = state["original_height"], state["original_width"]
    axis = (torch.arange(per_side) + 0.5) / per_side
    points = torch.stack(torch.meshgrid(axis * w, axis * h, indexing="xy"), dim=-1).reshape(-1, 1, 2).numpy()
    kept, scores = [], []
    for start in range(0, len(points), batch):
        chunk = points[start:start + batch]
        logits, iou, _ = model.predict_inst(state, point_coords=chunk, point_labels=np.ones(chunk.shape[:2], np.int32),
                                            multimask_output=True, return_logits=True)
        logits = torch.from_numpy(logits).to(device).reshape(-1, h, w)   # (B*3,H,W): 3 candidate masks per point (B=1 comes back unbatched)
        iou = torch.from_numpy(iou).to(device).reshape(-1)
        keep = iou >= iou_thresh
        logits, iou = logits[keep], iou[keep]
        # stability: how much the mask changes when the logit threshold moves by +-1
        inner, outer = (logits > 1).flatten(1).sum(1), (logits > -1).flatten(1).sum(1)
        keep = inner / outer.clamp(min=1) >= stability_thresh
        masks, iou = (logits > 0)[keep], iou[keep]
        keep = masks.flatten(1).sum(1) >= min_area
        kept.append(masks[keep].cpu())
        scores.append(iou[keep].cpu())
    masks, scores = torch.cat(kept), torch.cat(scores)
    if len(masks) == 0:
        return masks
    useful = ~masks.flatten(1).all(1)   # a mask covering the whole image says nothing
    masks, scores = masks[useful], scores[useful]
    if len(masks) == 0:
        return masks
    return masks[mask_nms(masks.to(device), scores.to(device), nms_thresh).cpu()]


def text_masks(processor, state, prompt):
    """SAM 3 concept prompt -> (bool (K,H,W), scores (K,)) of every instance found."""
    state = processor.set_text_prompt(prompt=prompt, state=state)
    return state["masks"][:, 0].cpu(), state["scores"].float().cpu()


def resize_masks(masks, size):
    """Bilinear resize of bool masks (N,H,W) to size=(h,w), thresholded at 0.5 like SAGA's --downsample_type mask."""
    return torch.nn.functional.interpolate(masks[None].float(), size=size, mode="bilinear", align_corners=False)[0] >= 0.5


def image_folder(root, downsample, downsample_type):
    """(folder, resize_images_ourselves)"""
    if downsample == 1 or downsample_type == "mask":
        return os.path.join(root, "images"), False
    folder = os.path.join(root, f"images_{downsample}")
    if os.path.isdir(folder):
        return folder, False
    print("No downsampled images, resizing them here.")
    return os.path.join(root, "images"), True


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_images(folder):
    """Image files of a folder as (file name, stem). The stem is PGSR's image_name (file name up to the first dot),
    the key under which get_scale.py and train_features.py look the masks up; two files sharing one would overwrite each other."""
    names = sorted(n for n in os.listdir(folder)
                   if n.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(folder, n)))
    stems = [n.split(".")[0] for n in names]
    clash = sorted({n for n, st in zip(names, stems) if stems.count(st) > 1})
    if clash:
        raise SystemExit(f"These images share one name before the first dot, which PGSR uses as the image name: {clash[:4]}")
    if not names:
        raise SystemExit(f"No images in {folder}")
    return list(zip(names, stems))


def slug(prompt):
    name = re.sub(r"[^A-Za-z0-9]+", "_", prompt).strip("_").lower()
    if not name:
        raise SystemExit(f"Cannot make a folder name from the prompt {prompt!r}")
    return name


def main():
    parser = ArgumentParser(description="SAM 3 masks for SAGA")
    parser.add_argument("--image_root", required=True, help="scene folder with images/ (the same one as -s for PGSR)")
    parser.add_argument("--sam3_checkpoint", required=True, help="local sam3.pt from huggingface.co/facebook/sam3")
    parser.add_argument("--downsample", default=1, type=int)
    parser.add_argument("--downsample_type", default="image", choices=["image", "mask"],
                        help="downsample then segment, or segment then downsample the masks")
    parser.add_argument("--points_per_side", default=32, type=int, help="grid mode: more points find smaller parts")
    parser.add_argument("--pred_iou", default=0.88, type=float, help="grid mode: minimum predicted mask IoU")
    parser.add_argument("--stability", default=0.90, type=float,
                        help="grid mode: minimum mask stability score (SAM 1's 0.95 removes nearly every large SAM 3 mask)")
    parser.add_argument("--text", nargs="+", help="concept prompts, e.g. \"chair\" \"leg of a chair\"; skips grid mode")
    parser.add_argument("--confidence", default=0.5, type=float, help="SAM 3 detection threshold for --text")
    parser.add_argument("--overwrite", action="store_true", help="replace existing mask files")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("SAM 3 needs a CUDA GPU.")
    device = "cuda"

    folder, resize_images = image_folder(args.image_root, args.downsample, args.downsample_type)
    if not os.path.isdir(folder):
        raise SystemExit(f"No image folder {folder}")
    images = list_images(folder)
    if args.text:
        out_dirs = {p: os.path.join(args.image_root, "text_masks", slug(p)) for p in args.text}
        if len(set(out_dirs.values())) < len(out_dirs):
            raise SystemExit("Two prompts give the same folder name")
    else:
        out_dirs = {None: os.path.join(args.image_root, "sam_masks")}
    settings = {"downsample": args.downsample, "downsample_type": args.downsample_type,
                "points_per_side": args.points_per_side, "pred_iou": args.pred_iou, "stability": args.stability,
                "confidence": args.confidence} if not args.text else {"downsample": args.downsample,
                "downsample_type": args.downsample_type, "confidence": args.confidence}
    for out in out_dirs.values():
        os.makedirs(out, exist_ok=True)
        meta = os.path.join(out, "settings.json")
        have = any(os.path.exists(os.path.join(out, st + ".pt")) for _, st in images)
        if have and not args.overwrite:
            old = json.load(open(meta)) if os.path.exists(meta) else None
            if old != settings:
                raise SystemExit(f"{out} has masks made with other or unknown settings ({old}). "
                                 f"Use --overwrite to replace them.")
        json.dump(settings, open(meta, "w"))

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    model = build_sam3_image_model(checkpoint_path=args.sam3_checkpoint, load_from_HF=False,
                                   enable_inst_interactivity=not args.text, device=device)
    processor = Sam3Processor(model, device=device, confidence_threshold=args.confidence)

    for name, stem in tqdm(images):
        if not args.overwrite and all(os.path.exists(os.path.join(o, stem + ".pt")) for o in out_dirs.values()):
            continue
        image = Image.open(os.path.join(folder, name)).convert("RGB")
        full_size = image.size
        if resize_images:
            image = image.resize((full_size[0] // args.downsample, full_size[1] // args.downsample), Image.BILINEAR)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            state = processor.set_image(image)
            if args.text:
                results = {p: text_masks(processor, state, p) for p in args.text}
            else:
                results = {None: (grid_masks(model, state, device, args.points_per_side, iou_thresh=args.pred_iou,
                                             stability_thresh=args.stability), None)}
        for prompt, (masks, scores) in results.items():
            if args.downsample_type == "mask" and args.downsample > 1 and len(masks):
                masks = resize_masks(masks, (full_size[1] // args.downsample, full_size[0] // args.downsample))
            if prompt is None:
                if len(masks) == 0:
                    raise SystemExit(f"SAM 3 found no masks in {name}; train_features.py needs at least one per image.")
                torch.save(masks, os.path.join(out_dirs[None], stem + ".pt"))
            else:
                torch.save({"masks": masks, "scores": scores}, os.path.join(out_dirs[prompt], stem + ".pt"))


if __name__ == "__main__":
    main()
