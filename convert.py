"""Raw photos in <scene>/input -> undistorted COLMAP dataset (<scene>/images, <scene>/sparse).

Same COLMAP steps as PGSR's converter, for one scene, and it never deletes or overwrites:
it stops if any of its output folders already exists.
"""
import os
import subprocess
from argparse import ArgumentParser


def main(args):
    scene = os.path.abspath(args.source_path)
    images, work = os.path.join(scene, "input"), os.path.join(scene, "distorted")
    if not os.path.isdir(images):
        raise SystemExit(f"No photos found: {images} does not exist.")
    taken = [n for n in ("images", "sparse", "stereo", "distorted", "database.db")
             if os.path.exists(os.path.join(scene, n))]
    if taken:
        raise SystemExit(f"Not touching {scene}: it already contains {', '.join(taken)}. "
                         "Move them away, or copy input/ into a new folder.")
    database, models = os.path.join(work, "database.db"), os.path.join(work, "sparse")
    os.makedirs(models)

    def colmap(*options):
        subprocess.run([args.colmap_executable, *options], check=True)

    cpu = args.no_gpu
    colmap("feature_extractor", "--database_path", database, "--image_path", images,
           "--ImageReader.single_camera", "1", "--ImageReader.camera_model", args.camera,
           *(["--SiftExtraction.use_gpu", "0"] if cpu else []))
    colmap("exhaustive_matcher", "--database_path", database,
           *(["--SiftMatching.use_gpu", "0"] if cpu else []))
    colmap("mapper", "--database_path", database, "--image_path", images, "--output_path", models,
           "--Mapper.ba_global_function_tolerance=0.000001")
    found = sorted(os.listdir(models))
    if len(found) > 1:
        print(f"WARNING: COLMAP split the photos into {len(found)} models; using model 0. "
              "Check how many images it registered.")
    colmap("image_undistorter", "--image_path", images, "--input_path", os.path.join(models, "0"),
           "--output_path", scene, "--output_type", "COLMAP")
    print("Done:", scene)


if __name__ == "__main__":
    parser = ArgumentParser("COLMAP converter")
    parser.add_argument("-s", "--source_path", required=True, help="scene folder containing input/")
    parser.add_argument("--camera", default="OPENCV")
    parser.add_argument("--colmap_executable", default="colmap")
    parser.add_argument("--no_gpu", action="store_true")
    main(parser.parse_args())
