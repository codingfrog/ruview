"""
Multi-AP RSSI fusion (ADR-022 / ADR-025).

The single-AP pipeline classifies presence/motion from one RSSI time series.
A multi-AP scan instead observes every visible BSSID — each acting as a
"pseudo-subcarrier" that responds differently to movement based on geometry.
This module fuses per-AP classifications into one verdict with spatial
diversity: a person who is invisible to one AP's link often perturbs another.

Fusion rules
------------
- **Presence**: detected if *any* AP reports presence (logical OR).
- **Motion level**: the maximum level across all APs (ABSENT < PRESENT_STILL <
  ACTIVE). One AP seeing strong motion is enough.
- **Best AP**: among the APs at the winning motion level, the one with the
  highest RSSI variance — the most informative link for that verdict.
- **Confidence**: the best confidence among the APs at the winning level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from v1.src.sensing.classifier import MotionLevel, PresenceClassifier, SensingResult
from v1.src.sensing.feature_extractor import RssiFeatureExtractor, RssiFeatures
from v1.src.sensing.rssi_collector import WifiSample

# Ordering used to pick the "loudest" motion verdict across APs.
_LEVEL_ORDER: Dict[MotionLevel, int] = {
    MotionLevel.ABSENT: 0,
    MotionLevel.PRESENT_STILL: 1,
    MotionLevel.ACTIVE: 2,
}


@dataclass
class MultiApResult:
    """Fused result across all observed access points."""

    motion_level: MotionLevel
    confidence: float
    presence_detected: bool
    n_aps: int                       # APs with enough samples to classify
    n_active_aps: int                # APs reporting motion (not ABSENT)
    best_ap_key: Optional[str]
    best_ap_ssid: str
    best_ap_features: Optional[RssiFeatures]
    per_ap: Dict[str, SensingResult] = field(default_factory=dict)


def aggregate_multi_ap(
    ap_samples: Dict[str, List[WifiSample]],
    ap_labels: Optional[Dict[str, str]] = None,
    extractor: Optional[RssiFeatureExtractor] = None,
    classifier: Optional[PresenceClassifier] = None,
    min_samples: int = 4,
) -> MultiApResult:
    """Fuse per-AP RSSI series into a single presence/motion verdict.

    Parameters
    ----------
    ap_samples : dict[str, list[WifiSample]]
        Per-AP RSSI time series, keyed by stable AP identity.
    ap_labels : dict[str, str], optional
        AP key -> SSID, for naming the best AP in the result.
    extractor, classifier : optional
        Reused across APs; defaults are created when not provided.
    min_samples : int
        Minimum samples an AP needs before it is classified (default 4).
    """
    extractor = extractor or RssiFeatureExtractor()
    classifier = classifier or PresenceClassifier()
    ap_labels = ap_labels or {}

    per_ap: Dict[str, SensingResult] = {}
    per_ap_features: Dict[str, RssiFeatures] = {}
    for key, samples in ap_samples.items():
        if len(samples) < min_samples:
            continue
        features = extractor.extract(samples)
        if features.n_samples < min_samples:
            continue
        per_ap_features[key] = features
        per_ap[key] = classifier.classify(features)

    n_aps = len(per_ap)
    if n_aps == 0:
        return MultiApResult(
            motion_level=MotionLevel.ABSENT,
            confidence=0.0,
            presence_detected=False,
            n_aps=0,
            n_active_aps=0,
            best_ap_key=None,
            best_ap_ssid="",
            best_ap_features=None,
            per_ap={},
        )

    presence = any(r.presence_detected for r in per_ap.values())
    n_active = sum(1 for r in per_ap.values() if r.motion_level != MotionLevel.ABSENT)
    max_level = max(
        (r.motion_level for r in per_ap.values()),
        key=lambda lvl: _LEVEL_ORDER[lvl],
    )

    # Among APs at the winning level, pick the one with the highest variance.
    candidates = [k for k, r in per_ap.items() if r.motion_level == max_level]
    best_key = max(candidates, key=lambda k: per_ap_features[k].variance)
    confidence = max(per_ap[k].confidence for k in candidates)

    return MultiApResult(
        motion_level=max_level,
        confidence=confidence,
        presence_detected=presence,
        n_aps=n_aps,
        n_active_aps=n_active,
        best_ap_key=best_key,
        best_ap_ssid=ap_labels.get(best_key, ""),
        best_ap_features=per_ap_features[best_key],
        per_ap=per_ap,
    )
