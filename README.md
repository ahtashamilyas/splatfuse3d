# Geometry-Verified 3D Gaussian Segmentation for Object and Part Extraction

## Install (Linux, NVIDIA GPU, one environment)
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

