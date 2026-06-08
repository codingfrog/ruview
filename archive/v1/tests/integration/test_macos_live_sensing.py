#!/usr/bin/env python3
"""
Live integration test: MacosWifiCollector → FeatureExtractor → Classifier.

Runs the full ADR-013 commodity sensing pipeline against a real macOS WiFi
interface using CoreWLAN (via the bundled Swift helper `mac_wifi.swift`) as the
RSSI source. This is the macOS sibling of ``test_windows_live_sensing.py``.

Usage:
    python -m pytest v1/tests/integration/test_macos_live_sensing.py -v -o "addopts=" -s

Requirements:
    - macOS with connected WiFi
    - Xcode Command Line Tools (`xcode-select --install`) for `swiftc`
    - scipy, numpy installed
"""
import platform
import shutil
import time

import pytest

# Skip the entire module unless we're on macOS with a Swift compiler available.
_IS_MACOS = platform.system() == "Darwin"


def _swiftc_available() -> bool:
    return shutil.which("swiftc") is not None


pytestmark = pytest.mark.skipif(
    not (_IS_MACOS and _swiftc_available()),
    reason="Requires macOS with Xcode Command Line Tools (swiftc) and WiFi",
)

from v1.src.sensing.rssi_collector import MacosWifiCollector, WifiSample
from v1.src.sensing.feature_extractor import RssiFeatureExtractor, RssiFeatures
from v1.src.sensing.classifier import PresenceClassifier, MotionLevel, SensingResult
from v1.src.sensing.backend import CommodityBackend, Capability


class TestMacosWifiCollectorLive:
    """Live tests against real macOS WiFi hardware (CoreWLAN)."""

    def test_collect_multiple_samples_over_time(self):
        collector = MacosWifiCollector(sample_rate_hz=10.0)
        collector.start()
        time.sleep(6)  # Collect samples via the Swift helper stream
        collector.stop()

        samples = collector.get_samples()
        assert len(samples) >= 5, f"Expected >= 5 samples, got {len(samples)}"

        rssi_values = [s.rssi_dbm for s in samples]
        print(f"\n  Collected {len(samples)} samples over ~6s")
        print(f"  RSSI range: {min(rssi_values):.1f} to {max(rssi_values):.1f} dBm")

        for s in samples:
            assert isinstance(s, WifiSample)
            assert -100 <= s.rssi_dbm <= 0, f"RSSI {s.rssi_dbm} out of range"
            assert s.noise_dbm <= 0
            assert 0.0 <= s.link_quality <= 1.0


class TestFullPipelineLive:
    """End-to-end: MacosWifiCollector → Extractor → Classifier."""

    def test_full_pipeline_produces_sensing_result(self):
        collector = MacosWifiCollector(sample_rate_hz=10.0)
        extractor = RssiFeatureExtractor(window_seconds=10.0)
        classifier = PresenceClassifier()

        collector.start()
        time.sleep(10)
        collector.stop()

        samples = collector.get_samples()
        assert len(samples) >= 5, f"Need >= 5 samples, got {len(samples)}"

        features = extractor.extract(samples)
        assert isinstance(features, RssiFeatures)
        assert features.n_samples >= 5
        print(f"\n  Features from {features.n_samples} samples:")
        print(f"    mean={features.mean:.2f} dBm")
        print(f"    variance={features.variance:.4f}")
        print(f"    motion_band={features.motion_band_power:.4f}")
        print(f"    breathing_band={features.breathing_band_power:.4f}")

        result = classifier.classify(features)
        assert isinstance(result, SensingResult)
        assert isinstance(result.motion_level, MotionLevel)
        assert 0.0 <= result.confidence <= 1.0
        print(f"\n  Classification:")
        print(f"    motion_level={result.motion_level.value}")
        print(f"    presence={result.presence_detected}")
        print(f"    confidence={result.confidence:.2%}")

    def test_commodity_backend_with_macos_collector(self):
        collector = MacosWifiCollector(sample_rate_hz=10.0)
        backend = CommodityBackend(collector=collector)

        assert backend.get_capabilities() == {Capability.PRESENCE, Capability.MOTION}

        backend.start()
        time.sleep(10)
        result = backend.get_result()
        backend.stop()

        assert isinstance(result, SensingResult)
        print(f"\n  CommodityBackend result:")
        print(f"    motion={result.motion_level.value}")
        print(f"    presence={result.presence_detected}")
        print(f"    confidence={result.confidence:.2%}")
