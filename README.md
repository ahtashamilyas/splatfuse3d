# Geometry-Verified 3D Gaussian Segmentation for Object and Part Extraction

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


## License

PGSR allows educational, research and non-profit use only, and requires modifications to be
open source; the Gaussian rasterizers carry similar non-commercial terms. See `licenses/`
and the `LICENSE.md` files under `submodules/`.
