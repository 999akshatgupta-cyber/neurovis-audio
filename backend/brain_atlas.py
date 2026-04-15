"""Brain Atlas Module
Maps TRIBE v2 fsaverage5 vertex activations to named brain regions
using MNI seed coordinates (no external downloads needed).
"""
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class BrainAtlas:
    """Maps fsaverage5 vertices to brain regions via MNI seed coordinates.
    No external atlas download required — uses geometry only.
    """

    # MNI seed coordinates (mm) for each visualization region.
    # Based on published peak coordinates from meta-analyses.
    MNI_SEEDS: dict[str, list[tuple]] = {
        "prefrontal":        [(-6,52,18),(6,52,18),(-30,46,22),(30,46,22),(-6,62,-6),(6,62,-6)],
        "acc":               [(-4,36,8),(4,36,8)],
        "motor":             [(-34,-18,58),(34,-18,58),(-2,-12,56),(2,-12,56)],
        "visual":            [(-8,-86,6),(8,-86,6),(-22,-96,4),(22,-96,4),(-18,-76,-6),(18,-76,-6)],
        "amygdalaL":         [(-24,-4,-20),(-20,-6,-16)],
        "amygdalaR":         [(24,-4,-20),(20,-6,-16)],
        "hippocampusL":      [(-26,-18,-16),(-28,-34,-8)],
        "hippocampusR":      [(26,-18,-16),(28,-34,-8)],
        "insulaL":           [(-38,4,2),(-34,14,0)],
        "insulaR":           [(38,4,2),(34,14,0)],
        "nucleusAccumbens":  [(-12,10,-4),(12,10,-4)],
        "hypothalamus":      [(-8,-14,6),(8,-14,6)],
        "basalGanglia":      [(-26,4,-2),(26,4,-2),(-22,-2,8),(22,-2,8)],
    }
    RADIUS_MM = 18.0

    def __init__(self):
        self._region_masks: dict[str, np.ndarray] = {}
        self._loaded = False

    def load(self) -> None:
        """Build vertex masks from fsaverage5 surface + MNI seed coordinates."""
        logger.info("Building brain atlas from fsaverage5 surface coordinates …")
        from nilearn import datasets, surface  # type: ignore

        fsaverage5 = datasets.fetch_surf_fsaverage("fsaverage5")
        coords_l = surface.load_surf_mesh(fsaverage5.pial_left).coordinates   # (10242, 3)
        coords_r = surface.load_surf_mesh(fsaverage5.pial_right).coordinates  # (10242, 3)
        coords = np.vstack([coords_l, coords_r])  # (20484, 3) in mm

        for viz_id, seeds in self.MNI_SEEDS.items():
            mask = np.zeros(20484, dtype=bool)
            for seed in seeds:
                dists = np.linalg.norm(coords - np.array(seed, dtype=float), axis=1)
                mask |= dists <= self.RADIUS_MM
            self._region_masks[viz_id] = mask
            logger.info(f"  {viz_id}: {int(mask.sum())} vertices")

        self._loaded = True
        logger.info("Brain atlas ready ✓")

    def get_region_activations(self, preds: np.ndarray) -> dict[str, float]:
        """Convert (n_timepoints, 20484) TRIBE v2 predictions → dict[region, 0-1 score]."""
        if not self._loaded:
            raise RuntimeError("Call BrainAtlas.load() before get_region_activations().")
        mean_act = preds.mean(axis=0)
        p5, p95 = np.percentile(mean_act, [5, 95])
        norm = np.clip((mean_act - p5) / max(p95 - p5, 1e-8), 0.0, 1.0)
        return {
            vid: float(norm[mask].mean()) if mask.any() else 0.0
            for vid, mask in self._region_masks.items()
        }

    @property
    def is_loaded(self) -> bool:
        return self._loaded
