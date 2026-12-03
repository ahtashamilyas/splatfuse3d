# PGSR reconstruction + SAGA segmentation (minimal)

PGSR makes the Gaussian `.ply`. SAGA only adds one 32-D feature per Gaussian; it never
changes the geometry.

| Rasterizer | Used for |
|---|---|
| `diff-plane-rasterization` (PGSR) | training, RGB rendering, depth for mask scales |
| `diff-gaussian-rasterization_contrastive_f` (SAGA) | rendering the 32-D features (PGSR's outputs 3 colour channels, so it cannot replace this one) |
| ~~`diff-gaussian-rasterization`~~, ~~`-depth`~~ | removed |

## Install (Linux, NVIDIA GPU, CUDA toolkit matching torch)

```bash
conda create -n pgsr_saga python=3.8 && conda activate pgsr_saga
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
pip install submodules/diff-plane-rasterization submodules/simple-knn submodules/diff-gaussian-rasterization_contrastive_f
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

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

# 2. SAM masks and their 3D scales
python extract_masks.py --image_root <scene> --sam_checkpoint_path sam_vit_h_4b8939.pth --downsample 4
python get_scale.py -m output/scene

# 3. affinity features (SAGA)
python train_features.py -m output/scene --feature_iterations 10000 --num_sampled_rays 1000

# 4. click to segment ("segment3d", then "save as"), then export the object
python gui.py -m output/scene
python export.py -m output/scene --mask segmentation_res/<name>.pt --out object.ply
```

## Judging quality

`evaluate.py` prints PSNR and SSIM and writes `render | photo` images plus `metrics.json` to
`output/scene/evaluation/`. It also reads original PGSR output folders, so for a baseline train
both with the same data and flags and evaluate both with it. Repeated GPU runs differ a little;
run each twice before reading much into a small gap. PSNR/SSIM measure appearance, not surface
accuracy: also look at the images, and at the mesh if geometry matters.
Once you are satisfied, you can train the final model without `--eval` to use every image
(then re-run steps 2-4).

Change one setting at a time from the baseline. PGSR suggests `--max_abs_split_points 0` for
weakly textured scenes (it switches off one splitting rule) and `--opacity_cull_threshold 0.05`
for fewer Gaussians (default 0.005); its benchmark scripts choose settings per dataset.

## Derived files are tied to one .ply

`mask_scales/`, `saga/features.pt` and saved selections record the SHA-256 of the
`point_cloud.ply` they came from, and the next step stops on a mismatch. After retraining,
re-run `get_scale.py` and `train_features.py` and select objects again. SAM masks depend only on
the images and can be kept.

**Already trained with original PGSR?** Skip step 1 and point `-m` at that output folder.

Out of memory in steps 2-3: raise `--downsample`, or train with `-r 2`.

## Files

| File | From |
|---|---|
| `train.py` | PGSR; viewer, tensorboard, in-training report and debug images removed |
| `gaussian_renderer.py` | PGSR `render` + SAGA feature render |
| `scene/`, `utils/`, `arguments.py` | PGSR (reader also accepts `sparse/0`) |
| `convert.py` | rewritten: same COLMAP steps, never deletes |
| `evaluate.py` | new: held-out and fixed-view metrics and renders |
| `extract_masks.py` | SAGA (default checkpoint path changed) |
| `get_scale.py` | rewritten: uses PGSR `plane_depth` |
| `train_features.py` | SAGA loss, rewritten around a single feature tensor |
| `segmentation.py` | new glue (~100 lines) |
| `gui.py` | SAGA GUI, adapted |
| `export.py` | new |

Results go to `output/scene/point_cloud/iteration_*/point_cloud.ply` (standard 3DGS layout)
and `output/scene/saga/features.pt`.

Not included: mesh extraction and benchmark scripts (PGSR), CLIP open-vocabulary notebook
(SAGA). For a mesh, run the original PGSR `render.py` on the same output folder.

## License

PGSR allows educational, research and non-profit use only, and requires modifications to be
open source; the Gaussian rasterizers carry similar non-commercial terms. See `licenses/`
and the `LICENSE.md` files under `submodules/`.
