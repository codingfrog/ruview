"""
Unit tests for macOS multi-AP RSSI sensing (ADR-022 / ADR-025).

These cover the platform-independent logic — scan-output parsing and multi-AP
fusion — so they run everywhere (no macOS / swiftc / hardware required).
"""
import math

import pytest

from v1.src.sensing.rssi_collector import (
    ApObservation,
    WifiSample,
    ap_key,
    parse_scan_line,
    parse_scan_output,
)
from v1.src.sensing.feature_extractor import RssiFeatureExtractor
from v1.src.sensing.classifier import MotionLevel, PresenceClassifier
from v1.src.sensing.multi_ap import aggregate_multi_ap


SAMPLE_SCAN = """
{"ssid":"HomeNetwork","bssid":"aa:bb:cc:dd:ee:ff","rssi":-52,"noise":-90,"channel":36,"band":"5GHz"}
{"ssid":"GuestWifi","bssid":"11:22:33:44:55:66","rssi":-71,"noise":-92,"channel":6,"band":"2.4GHz"}
{"ssid":"Redacted","bssid":"00:00:00:00:00:00","rssi":-65,"noise":-88,"channel":149,"band":"5GHz"}
"""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

class TestParseScanOutput:
    def test_parses_all_valid_lines(self):
        obs = parse_scan_output(SAMPLE_SCAN)
        assert len(obs) == 3
        assert obs[0].ssid == "HomeNetwork"
        assert obs[0].bssid == "aa:bb:cc:dd:ee:ff"
        assert obs[0].rssi_dbm == -52.0
        assert obs[0].channel == 36
        assert obs[0].band == "5GHz"

    def test_real_bssid_key_is_lowercased_mac(self):
        obs = parse_scan_line(
            '{"ssid":"X","bssid":"AA:BB:CC:DD:EE:FF","rssi":-50,"channel":1}'
        )
        assert obs is not None
        assert obs.key == "aa:bb:cc:dd:ee:ff"

    def test_redacted_bssid_gets_synthetic_key(self):
        obs = parse_scan_output(SAMPLE_SCAN)
        redacted = obs[2]
        assert redacted.ssid == "Redacted"
        # All-zeros MAC -> stable ssid:channel pseudo-key.
        assert redacted.key == "ssid:Redacted:ch:149"

    def test_error_and_junk_lines_skipped(self):
        text = '\n  \nnot json\n{"error":"No WiFi interface found"}\n{broken\n'
        assert parse_scan_output(text) == []

    def test_missing_rssi_skipped(self):
        assert parse_scan_line('{"ssid":"X","bssid":"aa:bb:cc:dd:ee:ff"}') is None

    def test_defaults_for_optional_fields(self):
        obs = parse_scan_line('{"rssi":-60}')
        assert obs is not None
        assert obs.ssid == ""
        assert obs.noise_dbm == -95.0
        assert obs.channel == 0


class TestApKey:
    def test_real_mac(self):
        assert ap_key("AA:BB:CC:DD:EE:FF", "Net", 36) == "aa:bb:cc:dd:ee:ff"

    @pytest.mark.parametrize("redacted", ["", "00:00:00:00:00:00", "0:0:0:0:0:0"])
    def test_redacted_variants(self, redacted):
        assert ap_key(redacted, "Net", 6) == "ssid:Net:ch:6"


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def _series(rssi_fn, n=60, rate_hz=10.0, base_ts=1_000_000.0):
    """Build a WifiSample series from a per-index RSSI function."""
    out = []
    for i in range(n):
        t = i / rate_hz
        out.append(WifiSample(
            timestamp=base_ts + t,
            rssi_dbm=rssi_fn(t),
            noise_dbm=-95.0,
            link_quality=0.5,
            tx_bytes=0, rx_bytes=0, retry_count=0,
            interface="ap",
        ))
    return out


def _still(t):
    return -60.0  # flat -> ~zero variance -> ABSENT


def _active(t, amp=6.0):
    return -50.0 + amp * math.sin(2.0 * math.pi * 1.0 * t)  # 1 Hz motion band


class TestAggregateMultiAp:
    def test_empty_input(self):
        result = aggregate_multi_ap({})
        assert result.n_aps == 0
        assert result.motion_level == MotionLevel.ABSENT
        assert result.presence_detected is False
        assert result.best_ap_key is None

    def test_aps_below_min_samples_skipped(self):
        result = aggregate_multi_ap({"a": _series(_active, n=3)})
        assert result.n_aps == 0

    def test_motion_is_or_across_aps(self):
        # One quiet AP, one with strong 1 Hz motion -> overall ACTIVE.
        ap_samples = {
            "quiet": _series(_still),
            "moving": _series(_active),
        }
        result = aggregate_multi_ap(
            ap_samples,
            ap_labels={"moving": "LivingRoom", "quiet": "Garage"},
        )
        assert result.n_aps == 2
        assert result.motion_level == MotionLevel.ACTIVE
        assert result.presence_detected is True
        assert result.n_active_aps == 1
        # Best AP is the moving one, named from labels.
        assert result.best_ap_key == "moving"
        assert result.best_ap_ssid == "LivingRoom"

    def test_best_ap_is_highest_variance_at_winning_level(self):
        ap_samples = {
            "weak": _series(lambda t: _active(t, amp=3.0)),
            "strong": _series(lambda t: _active(t, amp=8.0)),
        }
        result = aggregate_multi_ap(ap_samples)
        assert result.motion_level == MotionLevel.ACTIVE
        assert result.best_ap_key == "strong"

    def test_all_quiet_is_absent(self):
        result = aggregate_multi_ap({"a": _series(_still), "b": _series(_still)})
        assert result.n_aps == 2
        assert result.motion_level == MotionLevel.ABSENT
        assert result.n_active_aps == 0
