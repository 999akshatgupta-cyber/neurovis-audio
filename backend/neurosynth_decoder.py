import os
import gzip
import pickle
import pathlib
import time
import numpy as np
import nibabel as nib
import nilearn.surface
from nimare.dataset import Dataset
from nimare.decode.continuous import CorrelationDecoder

CACHE_DIR = pathlib.Path.home() / '.nimare' / 'neurosynth'
DB_PATH = CACHE_DIR / 'neurosynth_dataset.pkl.gz'
DECODER_CACHE = CACHE_DIR / 'neurovis_decoder.pkl.gz'

EMOTION_TERMS = [
    # Negative
    "fear", "threat", "pain", "disgust", "anger",
    "anxiety", "stress", "negative affect",
    # Positive
    "reward", "social",
    # Arousal / Alertness
    "arousal", "attention", "salience",
    # Cognitive
    "memory", "language", "decision making", "executive control",
    # Special
    "music", "emotion", "empathy", "familiarity",
    "anticipation"
]

# Simple mapping weights for Valence and Arousal dimensions based on term matches
# positive weight = increases the dimension, negative = decreases
AFFECT_WEIGHTS = {
    "fear":           {"v": -0.8, "a": 0.8},
    "threat":         {"v": -0.7, "a": 0.8},
    "pain":           {"v": -0.9, "a": 0.5},
    "disgust":        {"v": -0.7, "a": 0.4},
    "anger":          {"v": -0.8, "a": 0.7},
    "anxiety":        {"v": -0.6, "a": 0.6},
    "stress":         {"v": -0.6, "a": 0.7},
    "negative affect":{"v": -0.8, "a": 0.0},
    "reward":         {"v": 0.8,  "a": 0.6},
    "social":         {"v": 0.4,  "a": 0.2},
    "arousal":        {"v": 0.0,  "a": 1.0},
    "attention":      {"v": 0.0,  "a": 0.5},
    "salience":       {"v": 0.0,  "a": 0.6},
    "music":          {"v": 0.4,  "a": 0.3},
    "emotion":        {"v": 0.0,  "a": 0.4},
    "empathy":        {"v": 0.5,  "a": 0.1},
    "familiarity":    {"v": 0.3,  "a": -0.1},
    "anticipation":   {"v": 0.1,  "a": 0.6},
}

class NeurosynthDecoder:
    def __init__(self):
        self.decoder = None
        self.ready = False

        if not DB_PATH.exists():
            print(f"[NeurosynthDecoder] Missing database at {DB_PATH} — decoder offline.")
            return

        valid_terms = [f"terms_abstract_tfidf__{t}" for t in EMOTION_TERMS]

        # --- Fast path: load pre-fitted decoder from disk ---
        if DECODER_CACHE.exists():
            print("[NeurosynthDecoder] Loading cached decoder...")
            t0 = time.time()
            with gzip.open(DECODER_CACHE, 'rb') as f:
                self.decoder = pickle.load(f)
            print(f"[NeurosynthDecoder] Loaded in {time.time()-t0:.1f}s ✓")
            self.ready = True
            return

        # --- Slow path: fit decoder and cache to disk ---
        print("[NeurosynthDecoder] Loading Dataset...")
        t0 = time.time()
        dataset = Dataset.load(str(DB_PATH))
        print(f"[NeurosynthDecoder] Dataset loaded in {time.time()-t0:.1f}s")

        print("[NeurosynthDecoder] Fitting CorrelationDecoder (first-time only, ~2 min)...")
        t0 = time.time()
        self.decoder = CorrelationDecoder(features=valid_terms)
        self.decoder.fit(dataset)
        print(f"[NeurosynthDecoder] Fitted in {time.time()-t0:.1f}s")

        print("[NeurosynthDecoder] Caching fitted decoder to disk...")
        with gzip.open(DECODER_CACHE, 'wb') as f:
            pickle.dump(self.decoder, f)
        print(f"[NeurosynthDecoder] Cached at {DECODER_CACHE} ✓")
        self.ready = True


    def _surf_to_vol(self, surface_map_fsaverage5):
        """
        Projects a (20484,) fsaverage5 vertex map into a 3D NIfTI volume in MNI152 space.
        Uses a scatter approach: assigning surface vertex values to the nearest MNI voxels.
        """
        assert surface_map_fsaverage5.shape == (20484,), f"Expected fsaverage5 surface, got {surface_map_fsaverage5.shape}"
        
        from nilearn.datasets import fetch_surf_fsaverage, load_mni152_template
        from nilearn.image import smooth_img
        
        fsaverage = fetch_surf_fsaverage('fsaverage5')
        
        # Get 3D coordinates of the cortical vertices in MNI space
        coords_l, _ = nilearn.surface.load_surf_mesh(fsaverage.pial_left)
        coords_r, _ = nilearn.surface.load_surf_mesh(fsaverage.pial_right)
        coords_all = np.vstack((coords_l, coords_r))
        
        # Load the target 2mm MNI template to get its grid (affine matrix and shape)
        template = load_mni152_template(resolution=2)
        inv_affine = np.linalg.inv(template.affine)
        
        # Convert physical (x,y,z) coordinates to grid voxel indices (i,j,k)
        vox_indices = nib.affines.apply_affine(inv_affine, coords_all).astype(int)
        
        # Create an empty volume array
        vol_data = np.zeros(template.shape, dtype=np.float32)
        counts = np.zeros(template.shape, dtype=np.float32)
        
        # Scatter the vertex activation scores into the voxel grid
        for i, (x_idx, y_idx, z_idx) in enumerate(vox_indices):
            if (0 <= x_idx < template.shape[0] and
                0 <= y_idx < template.shape[1] and
                0 <= z_idx < template.shape[2]):
                vol_data[x_idx, y_idx, z_idx] += surface_map_fsaverage5[i]
                counts[x_idx, y_idx, z_idx] += 1
                
        # Average voxels that received multiple vertices
        mask = counts > 0
        vol_data[mask] /= counts[mask]
        
        # Wrap into a NIfTI Image object
        img = nib.Nifti1Image(vol_data, template.affine)
        
        # Apply slight spatial smoothing to fill gaps between the scattered vertices
        img = smooth_img(img, fwhm=6.0)
        return img

    def decode(self, surface_map_fsaverage5):
        """
        Decodes a surface map into emotional terms and Valence/Arousal scores.
        Returns: {
            "top_terms": list of string terms,
            "valence": float [-1.0, 1.0],
            "arousal": float [0.0, 1.0] 
        }
        """
        if not self.ready:
            return {"top_terms": ["baseline (decoder offline)"], "valence": 0.0, "arousal": 0.0}
            
        print("[NeurosynthDecoder] Projecting surface to MNI volume...")
        img = self._surf_to_vol(surface_map_fsaverage5)
        
        print("[NeurosynthDecoder] Running continuous decoding...")
        df = self.decoder.transform(img)
        
        # df index is feature names, column is "r" (correlation coefficient)
        # Strip the prefix Nimare uses: 'terms_abstract_tfidf__X' -> 'X'
        prefix = "terms_abstract_tfidf__"
        df.index = [idx.replace(prefix, "") for idx in df.index]
        
        # Sort by highest correlation
        df_sorted = df.sort_values(by="r", ascending=False)
        
        # Get top 5 positively correlated terms with their r scores
        top_terms = []
        for term, row in df_sorted.head(10).iterrows():
            if row["r"] > 0.05:  # Arbitrary small correlation threshold to avoid noisy zeros
                top_terms.append({
                    "term": term,
                    "r": float(row["r"])
                })
        
        # Fallback if no robust correlation
        if not top_terms:
            top_terms = [{"term": df_sorted.index[0], "r": float(df_sorted.iloc[0]["r"])}]
            
        # Calculate approximate Valence and Arousal
        # We take a weighted average of the Affect weights for the top correlating terms.
        v_total, a_total, w_total = 0.0, 0.0, 0.0
        for term, row in df_sorted.iterrows():
            r = row["r"]
            if r > 0.1 and term in AFFECT_WEIGHTS:
                w = r
                v_total += AFFECT_WEIGHTS[term]["v"] * w
                a_total += AFFECT_WEIGHTS[term]["a"] * w
                w_total += w
                
        valence = (v_total / w_total) if w_total > 0 else 0.0
        arousal = (a_total / w_total) if w_total > 0 else 0.5
        
        # Normalize into clean ranges for the UI:
        # Valence: [-1.0, 1.0]
        # Arousal: [0.0, 1.0] - usually arousal weights are 0 to 1, but let's clamp.
        valence = max(min(valence, 1.0), -1.0)
        arousal = max(min(arousal, 1.0), 0.0)

        # Truncate top terms to 5
        top_terms = top_terms[:5]

        return {
            "top_terms": top_terms,
            "valence": valence,
            "arousal": arousal
        }

if __name__ == '__main__':
    print("Testing Decoder Initiation...")
    dec = NeurosynthDecoder()
    if dec.ready:
        print("Ready. Testing decode on random fsaverage5 map...")
        fake_map = np.random.randn(20484).astype(np.float32)
        res = dec.decode(fake_map)
        print("Result:", res)
