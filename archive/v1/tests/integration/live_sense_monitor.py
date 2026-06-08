#!/usr/bin/env python3
"""
Live WiFi sensing monitor — collects RSSI from your machine's own WiFi adapter
and classifies presence/motion in real-time using the ADR-013 commodity
sensing pipeline. No ESP32 required: this is the "laptop-only" sensing mode.

The collector is selected automatically for the host platform (ADR-049):
    - macOS:   MacosWifiCollector   (CoreWLAN via the bundled Swift helper)
    - Windows: WindowsWifiCollector (``netsh wlan show interfaces``)
    - Linux:   LinuxWifiCollector   (/proc/net/wireless + ``iw``)
    - fallback: SimulatedCollector  (deterministic synthetic signal)

Usage:
    # Auto-detect the platform collector (recommended):
    python v1/tests/integration/live_sense_monitor.py

    # Force a specific source / sample rate / sensitivity:
    python v1/tests/integration/live_sense_monitor.py --source macos --rate 10
    python v1/tests/integration/live_sense_monitor.py --source simulated

macOS notes:
    - Requires Xcode Command Line Tools (`xcode-select --install`) the first
      run — the Swift helper (`mac_wifi.swift`) is compiled automatically.
    - CoreWLAN's `rssiValue()` may report 0 unless the process has WiFi/Location
      access; grant it if RSSI looks flat at 0 dBm.

Walk around the room (especially between laptop and router) to trigger detection.
Press Ctrl+C to stop.
"""
import argparse
import os
import sys
import time

# Make the script runnable directly (python v1/tests/integration/live_sense_monitor.py)
# by ensuring the `archive/` root — which holds the `v1` package — is importable.
_ARCHIVE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _ARCHIVE_ROOT not in sys.path:
    sys.path.insert(0, _ARCHIVE_ROOT)

from v1.src.sensing.rssi_collector import MacosMultiApCollector, create_collector
from v1.src.sensing.feature_extractor import RssiFeatureExtractor
from v1.src.sensing.classifier import PresenceClassifier
from v1.src.sensing.multi_ap import aggregate_multi_ap

WINDOW_SEC = 15.0        # Analysis window
REPORT_INTERVAL = 3.0    # Print classification every N seconds
MULTI_AP_WINDOW_SEC = 30.0   # Wider window — CoreWLAN scans run at ~0.3-0.5 Hz


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Live WiFi presence/motion monitor (laptop-only, ADR-013).",
    )
    parser.add_argument(
        "--source", default="auto",
        choices=["auto", "macos", "windows", "linux", "simulated"],
        help="WiFi collector to use (default: auto-detect for this platform).",
    )
    parser.add_argument(
        "--rate", type=float, default=10.0,
        help="Target sample rate in Hz (default: 10). Windows netsh is capped "
             "to ~2 Hz internally regardless of this value.",
    )
    parser.add_argument(
        "--interface", default="wlan0",
        help="WiFi interface name (Linux/Windows only; ignored on macOS).",
    )
    parser.add_argument(
        "--presence-threshold", type=float, default=0.3,
        help="RSSI variance threshold for presence (default: 0.3, tuned for "
             "quantized RSSI sources).",
    )
    parser.add_argument(
        "--motion-threshold", type=float, default=0.05,
        help="Motion-band energy threshold (default: 0.05).",
    )
    parser.add_argument(
        "--multi-ap", action="store_true",
        help="macOS only: scan ALL visible BSSIDs (each AP a pseudo-subcarrier) "
             "for spatial diversity, instead of polling the single connected AP.",
    )
    parser.add_argument(
        "--scan-interval", type=float, default=2.5,
        help="Multi-AP only: seconds between CoreWLAN scans (default: 2.5).",
    )
    return parser.parse_args(argv)


def run_multi_ap(args):
    """macOS multi-AP monitor: fuse presence/motion across all visible BSSIDs."""
    collector = MacosMultiApCollector(scan_interval_s=args.scan_interval)
    extractor = RssiFeatureExtractor(window_seconds=MULTI_AP_WINDOW_SEC)
    classifier = PresenceClassifier(
        presence_variance_threshold=args.presence_threshold,
        motion_energy_threshold=args.motion_threshold,
    )

    print("=" * 65)
    print("  WiFi-DensePose Live Sensing Monitor — MULTI-AP (ADR-022/025)")
    print("  Pipeline: MacosMultiApCollector -> per-AP Extractor -> Fusion")
    print("=" * 65)
    print(f"  Platform:      {sys.platform}")
    print(f"  Scan interval: {args.scan_interval}s (~{collector.sample_rate_hz:.2f} Hz)")
    print(f"  Window:        {MULTI_AP_WINDOW_SEC}s")
    print()
    print("  Scanning nearby APs... walk around to perturb the links.")
    print("  Press Ctrl+C to stop.")
    print("-" * 65)

    collector.start()
    try:
        last_report = 0.0
        while True:
            time.sleep(0.5)
            now = time.time()
            if now - last_report < REPORT_INTERVAL:
                continue
            last_report = now

            ap_samples = collector.get_ap_samples()
            labels = collector.get_ap_labels()
            n_seen = len(ap_samples)
            result = aggregate_multi_ap(
                ap_samples, ap_labels=labels,
                extractor=extractor, classifier=classifier,
            )
            if result.n_aps == 0:
                print(f"  [{time.strftime('%H:%M:%S')}] Buffering... "
                      f"({n_seen} APs seen, need >=4 samples each)")
                continue

            level_icon = {
                "absent": "  ", "present_still": "🧍", "active": "🏃",
            }.get(result.motion_level.value, "??")
            top_var = result.best_ap_features.variance if result.best_ap_features else 0.0
            print(
                f"  [{time.strftime('%H:%M:%S')}] "
                f"APs: {result.n_aps:2d} active: {result.n_active_aps:2d} | "
                f"{result.motion_level.value:14s} {level_icon} "
                f"({result.confidence:.0%}) | "
                f"top: {result.best_ap_ssid or result.best_ap_key} "
                f"(var {top_var:.3f})"
            )
    except KeyboardInterrupt:
        print()
        print("-" * 65)
        ap_samples = collector.get_ap_samples()
        result = aggregate_multi_ap(
            ap_samples, ap_labels=collector.get_ap_labels(),
            extractor=extractor, classifier=classifier,
        )
        print("  SUMMARY")
        print(f"    APs observed:   {len(ap_samples)}")
        print(f"    APs classified: {result.n_aps}")
        print(f"    Active APs:     {result.n_active_aps}")
        print(f"    Final verdict:  {result.motion_level.value} "
              f"({result.confidence:.0%})")
        if result.best_ap_features is not None:
            print(f"    Top AP:         {result.best_ap_ssid or result.best_ap_key} "
                  f"(variance {result.best_ap_features.variance:.4f})")
        print("=" * 65)
    finally:
        collector.stop()


def main(argv=None):
    args = parse_args(argv)

    if args.multi_ap:
        try:
            run_multi_ap(args)
        except RuntimeError as exc:
            print(f"\nMulti-AP sensing unavailable: {exc}", file=sys.stderr)
            sys.exit(1)
        return

    collector = create_collector(
        preferred=args.source,
        interface=args.interface,
        sample_rate_hz=args.rate,
    )
    # The chosen collector may clamp the requested rate (e.g. Windows netsh),
    # so read it back for accurate window sizing and reporting.
    sample_rate = collector.sample_rate_hz

    extractor = RssiFeatureExtractor(window_seconds=WINDOW_SEC)
    classifier = PresenceClassifier(
        presence_variance_threshold=args.presence_threshold,
        motion_energy_threshold=args.motion_threshold,
    )

    print("=" * 65)
    print("  WiFi-DensePose Live Sensing Monitor (ADR-013)")
    print(f"  Pipeline: {type(collector).__name__} -> Extractor -> Classifier")
    print("=" * 65)
    print(f"  Platform:     {sys.platform}")
    print(f"  Sample rate:  {sample_rate} Hz")
    print(f"  Window:       {WINDOW_SEC}s")
    print(f"  Report every: {REPORT_INTERVAL}s")
    print()
    print("  Collecting baseline... walk around after 15s to test detection.")
    print("  Press Ctrl+C to stop.")
    print("-" * 65)

    collector.start()

    try:
        last_report = 0.0
        while True:
            time.sleep(0.5)
            now = time.time()
            if now - last_report < REPORT_INTERVAL:
                continue
            last_report = now

            samples = collector.get_samples()
            n = len(samples)
            if n < 4:
                print(f"  [{time.strftime('%H:%M:%S')}] Buffering... ({n} samples)")
                continue

            rssi_vals = [s.rssi_dbm for s in samples]
            features = extractor.extract(samples)
            result = classifier.classify(features)

            # Motion bar visualization
            bar_len = min(40, max(0, int(features.variance * 20)))
            bar = "#" * bar_len + "." * (40 - bar_len)

            level_icon = {
                "absent": "  ",
                "present_still": "🧍",
                "active": "🏃",
            }.get(result.motion_level.value, "??")

            print(
                f"  [{time.strftime('%H:%M:%S')}] "
                f"RSSI: {features.mean:6.1f} dBm | "
                f"var: {features.variance:6.3f} | "
                f"motion_e: {features.motion_band_power:7.4f} | "
                f"breath_e: {features.breathing_band_power:7.4f} | "
                f"{result.motion_level.value:14s} {level_icon} "
                f"({result.confidence:.0%})"
            )
            print(f"           [{bar}] n={n} rssi=[{min(rssi_vals):.0f}..{max(rssi_vals):.0f}]")

    except KeyboardInterrupt:
        print()
        print("-" * 65)
        print("  Stopped. Final sample count:", len(collector.get_samples()))

        # Print summary
        samples = collector.get_samples()
        if len(samples) >= 4:
            features = extractor.extract(samples)
            result = classifier.classify(features)
            rssi_vals = [s.rssi_dbm for s in samples]
            print()
            print("  SUMMARY")
            print(f"    Duration:       {samples[-1].timestamp - samples[0].timestamp:.1f}s")
            print(f"    Total samples:  {len(samples)}")
            print(f"    RSSI range:     {min(rssi_vals):.1f} to {max(rssi_vals):.1f} dBm")
            print(f"    RSSI variance:  {features.variance:.4f}")
            print(f"    Motion energy:  {features.motion_band_power:.4f}")
            print(f"    Breath energy:  {features.breathing_band_power:.4f}")
            print(f"    Change points:  {features.n_change_points}")
            print(f"    Final verdict:  {result.motion_level.value} ({result.confidence:.0%})")
        print("=" * 65)
    finally:
        collector.stop()


if __name__ == "__main__":
    main()
