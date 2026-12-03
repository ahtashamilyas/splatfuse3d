"""Glue between the PGSR Gaussians and the SAGA segmentation.

The affinity-feature stage never moves, adds or removes a Gaussian, so the only new data is
one 32-D vector per Gaussian of the PGSR .ply (plus the small scale gate).
"""
import hashlib
import os
import torch
from scene.gaussian_model import GaussianModel

FEATURE_DIM = 32


def feature_file(model_path):
    return os.path.join(model_path, "saga", "features.pt")


def scene_ply(model_path, iteration):
    return os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_same_ply(recorded, current, what, remedy):
    """Equal Gaussian counts prove nothing, so every derived file records the hash of its .ply."""
    if recorded != current:
        raise SystemExit(f"{what} was not made from this point_cloud.ply. {remedy}")


class Segmentable:
    """segment / roll back / clear, as used by the SAGA GUI."""
    FIELDS = ()

    def reset_segments(self):
        self.history = []
        self.segment_times = 0
        self._mask = torch.ones(self._xyz.shape[0], dtype=torch.float, device=self._xyz.device)

    def segment(self, mask):
        mask = mask.squeeze()
        if torch.count_nonzero(mask) == 0:
            mask = ~mask
            print("The mask is empty, keeping all current Gaussians.")
        self.history.append({name: getattr(self, name) for name in self.FIELDS})
        for name in self.FIELDS:
            setattr(self, name, getattr(self, name)[mask])
        # _mask stays full length: entries equal to segment_times + 1 are currently selected
        self.segment_times += 1
        current = self._mask[self._mask == self.segment_times]
        current[mask] += 1
        self._mask[self._mask == self.segment_times] = current

    def roll_back(self):
        if self.history:
            for name, value in self.history.pop().items():
                setattr(self, name, value)
            self._mask[self._mask == self.segment_times + 1] -= 1
            self.segment_times -= 1

    def clear_segment(self):
        if self.history:
            for name, value in self.history[0].items():
                setattr(self, name, value)
            self.reset_segments()


class SceneModel(Segmentable, GaussianModel):
    """The PGSR Gaussians."""
    FIELDS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")

    def load_ply(self, path):
        super().load_ply(path)
        self.ply_sha256 = file_sha256(path)
        self.reset_segments()


class FeatureModel(Segmentable):
    """Frozen PGSR geometry + one affinity feature per Gaussian."""
    FIELDS = ("_xyz", "_opacity", "_scaling", "_rotation", "_point_features")

    def __init__(self, scene_gaussians):
        self.scene = scene_gaussians

    def attach(self, point_features):
        """Take the geometry of the (unsegmented) scene and put the features on it."""
        s = self.scene
        assert point_features.shape == (s.get_xyz.shape[0], FEATURE_DIM)
        self._xyz = s._xyz.detach()
        self._opacity = s._opacity.detach()
        self._scaling = s._scaling.detach()
        self._rotation = s._rotation.detach()
        self._point_features = point_features
        self.reset_segments()

    def load(self, path):
        data = torch.load(path)
        require_same_ply(data.get("ply_sha256"), self.scene.ply_sha256, path,
                         "Re-run get_scale.py and train_features.py, or pass the matching -s iteration.")
        self.attach(data["features"].to(self.scene.get_xyz.device))

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    @property
    def get_rotation(self):
        return torch.nn.functional.normalize(self._rotation)

    @property
    def get_point_features(self):
        return self._point_features
