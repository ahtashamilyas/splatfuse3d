# Geometry-Verified 3D Gaussian Segmentation for Object and Part Extraction

## Install (Linux, NVIDIA GPU, one environment)

Tested combination: **Python 3.10, torch 2.7.0, torchvision 0.22.0, CUDA 12.6** (SAM 3 asks for CUDA >= 12.6; use the `cu128`
wheels instead on RTX 50xx). You need a CUDA toolkit (`nvcc`) of the same version as the torch wheel to build the three extensions.
```bash
conda create -n pgsr_saga python=3.10 && conda activate pgsr_saga
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
export TORCH_CUDA_ARCH_LIST="8.6"     # your GPU's compute capability (3090/4090-class: 8.6 / 8.9)
pip install --no-build-isolation submodules/diff-plane-rasterization submodules/simple-knn submodules/diff-gaussian-rasterization_contrastive_f
git clone https://github.com/facebookresearch/sam3 ../sam3_src && git -C ../sam3_src checkout 931158e   # the commit this code was written against
pip install -e ../sam3_src   # keep the clone OUTSIDE this folder: a ./sam3 folder here shadows the package
```
Get `sam3.pt` from https://huggingface.co/facebook/sam3 (gated: accept the licence first) and pass it with `--sam3_checkpoint`.

What made one environment possible (all checked, see Known limits for what was not):
- SAM 3's README asks for Python 3.12, but its `pyproject.toml` allows 3.8+ and the model, point head and text path build and run on 3.10.
- The CUDA sources gained `#include <cstdint>` (`rasterizer_impl.h`) and `#include <cfloat>` (`simple_knn.cu`), which newer compilers need, and `.data<T>()` became `.data_ptr<T>()`.
- `train.py` loads its own checkpoint with `weights_only=False` (torch >= 2.6 refuses the numpy scalar inside it).
- `pytorch3d` is gone: its quaternion helper is `build_rotation` (same matrix, max difference 6e-7) and its kNN is `scipy.spatial.cKDTree` (same neighbours).

## Run

Data: `<scene>/images` and an **undistorted** COLMAP model (PINHOLE) in `<scene>/sparse`
or `<scene>/sparse/0`.

```bash
# 0. only if you start from raw photos in <scene>/input (needs COLMAP;
#    stops instead of overwriting if outputs already exist)
python convert.py -s <scene>

# 1. reconstruction (PGSR defaults; --eval holds out every 8th image)            
python train.py -s <scene> -m output/scene --eval
python evaluate.py -m output/scene --iteration 7000
python evaluate.py -m output/scene --iteration 30000

# 2. SAM 3 masks of everything in every image, then their 3D scales               
python extract_masks.py --image_root <scene> --sam3_checkpoint sam3.pt --downsample 4
python get_scale.py -m output/scene

# 3. affinity features (SAGA)                              
python train_features.py -m output/scene --feature_iterations 10000 --num_sampled_rays 1000

# 4a. select by clicking ("segment3d", then "save as")     
python gui.py -m output/scene

# 4b. or select by text: SAM 3 finds the concept in the images, the features lift it to 3D
python extract_masks.py --image_root <scene> --sam3_checkpoint sam3.pt --downsample 4 --text "chair" "leg of a chair"  
python segment_text.py -m output/scene --text "chair" "leg of a chair"                                                 
python export.py -m output/scene --mask segmentation_res/chair.pt --instance 0 --out chair0.ply   # one instance (omit --instance for all)

# 5. export the object
python export.py -m output/scene --mask segmentation_res/<name>.pt --out object.ply
```
Text selections are saved as `segmentation_res/<prompt with _>.pt` (e.g. `leg_of_a_chair.pt`), the same file the GUI writes.

## What changed with SAM 3

| | before | now |
|---|---|---|
| mask model | SAM 1 ViT-H automatic mask generator | SAM 3 (`sam3.pt`) |
| `sam_masks/<image>.pt` | bool (N,H,W) | same format, name and meaning; `get_scale.py`, `train_features.py` untouched |
| text queries | none | `extract_masks.py --text` + `segment_text.py`, no CLIP/SigLIP |
| GUI clicking | scale-gated SAGA features | unchanged (no SAM at click time) |

`segment_text.py` (per prompt):
1. each SAM 3 mask is lifted to the PGSR Gaussians it covers: centre projected into the mask, depth equal to PGSR's
   plane depth (`--depth_tol`), so occluded Gaussians do not count;
2. masks of different views that cover the same Gaussians (`--assoc_iou`) form one instance; two masks of one view never do;
3. each instance gets its own SAGA feature scale (median 3D size of its masks, or `--scale`) and one feature query per mask;
4. candidates = Gaussians within `--threshold` cosine of a query; a candidate is kept only if, in the views that see it, at
   least `--min_support` of them have it inside the instance's masks (Gaussians no view sees cannot be checked and are kept unless you pass `--drop_unseen`; the log says how many).

The output keeps the GUI's `{"mask", "ply_sha256"}` (`mask` = all instances together) and adds `instances` (K,N),
`scores` (mean SAM 3 score, sorted best first) and `scales`. `export.py --instance k` exports one.

## Files

`extract_masks.py` SAM 3 masks (grid / text) · `segment_text.py` text selection · `get_scale.py` 3D size per mask (PGSR plane depth) ·
`train_features.py` SAGA features · `gui.py` click selection · `export.py` object `.ply` · `evaluate.py` PSNR/SSIM ·
`convert.py` COLMAP · `train.py`, `scene/`, `utils/`, `gaussian_renderer.py`, `arguments.py` PGSR (merged trainer) · `segmentation.py` glue ·
`test_segment_text.py` synthetic-geometry tests · `licenses/` PGSR and SAGA licences (required, keep them).

## Known limits

- SAM 3 has no "segment everything" mode. The default mode runs SAM 3's point head on a grid (`--points_per_side`, `--pred_iou`,
  `--stability`) and filters like SAM's automatic generator, except that overlapping masks are suppressed by mask IoU, not box IoU
  (box IoU wrongly removed thin neighbours in a test). SAM 3's repository gives no thresholds for this use, so the SAM 1 values
  are kept and untuned; parts smaller than one grid cell get no point.
- Text selection needs tuning per scene: `--threshold`, `--assoc_iou`, `--min_support`, `--depth_tol` are untested defaults.
  Instances only seen in one view, or never visible to a mask, are dropped; two touching instances that SAM 3 always merges stay one.
- The visibility test compares Gaussian centres with PGSR plane depth; thick or semi-transparent Gaussians can fail it.
- SAM 3 hardcodes CUDA in places: a GPU is required for `extract_masks.py`.
- Verified on CPU only: SAM 3 with random weights, a synthetic scene and synthetic geometry. The whole Python pipeline (train, resume,
  evaluate, get_scale, train_features, segment_text, export) ran on Python 3.10 + torch 2.7.0 with a CPU stand-in for the rasterizers.
- The CUDA sources were only syntax-checked with clang 18 against CUDA 12.6 and torch 2.7 headers; they were not compiled with `nvcc`,
  linked or run. No real `sam3.pt`, no GPU, no real scene. If `pip install` of an extension fails, send the first error.
