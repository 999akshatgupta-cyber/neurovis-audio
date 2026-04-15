"""TRIBE v2 Audio Brain Analysis Pipeline
Audio file → TRIBE v2 predictions → AAL Brain Atlas → Emotion Insights
"""
import json
import logging
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .brain_atlas import BrainAtlas
from .neurosynth_decoder import NeurosynthDecoder

logger = logging.getLogger(__name__)

EMOTION_MAP_PATH = Path(__file__).parent / "region_emotion_map.json"


class AudioBrainAnalyzer:
    """End-to-end pipeline: audio → brain activations → emotional insights."""

    def __init__(
        self,
        model_repo: str = "facebook/tribev2",
        cache_folder: str = "./cache",
    ):
        self.model_repo = model_repo
        self.cache_folder = cache_folder
        self._model = None
        self.atlas = BrainAtlas()
        self.decoder = NeurosynthDecoder()

        with open(EMOTION_MAP_PATH, "r") as f:
            self._emotion_map: dict = json.load(f)["regions"]

    # ── Model Loading ────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Downloads TRIBE v2 weights from HuggingFace and loads the model.
        First call takes several minutes depending on internet speed (~1-3 GB).
        Subsequent calls are instant because weights are cached locally.
        """
        logger.info(f"Loading TRIBE v2 from '{self.model_repo}' …")
        from tribev2 import TribeModel  # type: ignore

        self._model = TribeModel.from_pretrained(
            self.model_repo, cache_folder=self.cache_folder, device="cpu"
        )
        self.atlas.load()
        logger.info("TRIBE v2 model and brain atlas ready ✓")

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self.atlas.is_loaded

    # ── Main Entry Point ─────────────────────────────────────────────────────

    def analyze(
        self,
        audio_path: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> dict:
        """Analyze an audio file. Falls back to demo mode if model not loaded."""
        if not self.is_ready:
            logger.warning("TRIBE v2 not loaded — running in demo mode")
            return self._demo_analyze(audio_path)

        return self._tribe_analyze(audio_path, progress_cb)

    # ── TRIBE v2 Mode ────────────────────────────────────────────────────────

    def _tribe_analyze(self, audio_path: str, progress_cb) -> dict:
        t0 = time.time()
        _prog(progress_cb, 10, "Extracting audio features …")

        events = self._model.get_events_dataframe(audio_path=str(audio_path))
        _prog(progress_cb, 40, "Running TRIBE v2 brain model …")

        preds, _ = self._model.predict(events, verbose=False)
        # preds: (n_timepoints, 20484) — raw fMRI-like predictions
        _prog(progress_cb, 65, "Mapping brain regions …")

        region_acts = self.atlas.get_region_activations(preds)
        _prog(progress_cb, 78, "Decoding emotional patterns (NeuroSynth) …")

        # --- NiMARE meta-analytic decoding ---
        # Average across time, then decode the mean brain pattern
        mean_map = preds.mean(axis=0).astype(np.float32)  # (20484,)
        decoded = self.decoder.decode(mean_map)
        _prog(progress_cb, 90, "Building insights …")

        insights = self._build_insights(region_acts, decoded_terms=decoded.get("top_terms", []))
        return {
            "region_activations": region_acts,
            "region_insights": insights["insights"],
            "top_emotions": decoded.get("top_terms", insights["top_emotions"]),
            "valence": float(decoded.get("valence", 0.0)),
            "arousal": float(decoded.get("arousal", 0.5)),
            "brain_summary": insights["summary"],
            "n_timepoints": int(preds.shape[0]),
            "processing_mode": "tribe_v2+neurosynth",
            "processing_time": round(time.time() - t0, 2),
        }

    # ── Demo Mode ────────────────────────────────────────────────────────────

    def _demo_analyze(self, audio_path: str) -> dict:
        """Generates realistic activations from simple audio features.
        Used when TRIBE v2 model weights have not been downloaded yet.
        """
        t0 = time.time()
        arousal = self._estimate_arousal(audio_path)
        rng = np.random.default_rng(42)

        region_acts = {
            "amygdalaL":       float(np.clip(arousal * 0.90 + rng.uniform(-0.08, 0.08), 0, 1)),
            "amygdalaR":       float(np.clip(arousal * 0.85 + rng.uniform(-0.08, 0.08), 0, 1)),
            "acc":             float(np.clip(arousal * 0.72, 0, 1)),
            "prefrontal":      float(np.clip(0.65 - arousal * 0.35, 0, 1)),
            "hippocampusL":    float(np.clip(arousal * 0.52, 0, 1)),
            "hippocampusR":    float(np.clip(arousal * 0.48, 0, 1)),
            "insulaL":         float(np.clip(arousal * 0.62, 0, 1)),
            "insulaR":         float(np.clip(arousal * 0.58, 0, 1)),
            "nucleusAccumbens":float(np.clip(arousal * 0.42, 0, 1)),
            "hypothalamus":    float(np.clip(arousal * 0.55, 0, 1)),
            "basalGanglia":    float(np.clip(arousal * 0.38, 0, 1)),
            "motor":           float(np.clip(arousal * 0.30, 0, 1)),
            "visual":          float(np.clip(0.20 + rng.uniform(0, 0.10), 0, 1)),
        }

        insights = self._build_insights(region_acts)
        return {
            "region_activations": region_acts,
            "region_insights": insights["insights"],
            "top_emotions": insights["top_emotions"],
            "valence": 0.0,
            "arousal": 0.5,
            "brain_summary": "⚠️ Demo mode — TRIBE v2 model not loaded yet. "
                             + insights["summary"],
            "n_timepoints": 5,
            "processing_mode": "demo",
            "processing_time": round(time.time() - t0, 2),
        }

    def _estimate_arousal(self, audio_path: str) -> float:
        """Quick arousal estimate from audio RMS volume (0 → 1)."""
        try:
            import soundfile as sf  # type: ignore
            data, _ = sf.read(str(audio_path))
            rms = float(np.sqrt(np.mean(np.asarray(data, dtype=float) ** 2)))
            return float(np.clip(rms * 15, 0.2, 1.0))
        except Exception:
            return 0.5

    # ── Insight Builder ──────────────────────────────────────────────────────

    def _build_insights(self, activations: dict[str, float], decoded_terms: list | None = None) -> dict:
        insights = []
        seen_terms: list = []

        for region_id, score in sorted(activations.items(), key=lambda x: -x[1]):
            info = self._emotion_map.get(region_id)
            if not info or score < 0.15:
                continue

            level = _level(score)
            # Use NiMARE decoded terms if available, otherwise fall back to static JSON terms
            region_terms = decoded_terms if decoded_terms else info.get("terms", [])[:4]
            seen_terms.extend(region_terms[:2])

            insights.append({
                "region_id":    region_id,
                "display_name": info.get("display_name", region_id),
                "activation":   round(score, 3),
                "level":        level,
                "terms":        region_terms[:4],
                "description":  info.get("description", ""),
                "color":        info.get("color", "#ffffff"),
                "facts":        info.get("facts", []),
            })

        # Deduplicate terms, keep top 5
        unique_terms: list = []
        seen_set: set[str] = set()
        for t in seen_terms:
            t_str = t["term"] if isinstance(t, dict) else t
            if t_str not in seen_set:
                seen_set.add(t_str)
                unique_terms.append(t)
            if len(unique_terms) == 5:
                break

        top3 = [i["display_name"] for i in insights[:3]]
        source = "NeuroSynth meta-analysis" if decoded_terms else "region atlas"
        
        # summary needs strings, not dicts
        summary_terms = [t["term"] if isinstance(t, dict) else t for t in unique_terms[:3]]
        summary = (
            f"Most active regions: {', '.join(top3)}. "
            f"Key patterns ({source}): {', '.join(summary_terms)}."
        ) if top3 else "No significant activations detected."

        return {
            "insights": insights, "top_emotions": unique_terms, "summary": summary}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _prog(cb, pct: int, msg: str):
    if cb:
        cb(pct, msg)


def _level(score: float) -> str:
    if score >= 0.65:
        return "high"
    if score >= 0.40:
        return "moderate"
    if score >= 0.20:
        return "low"
    return "suppressed"
