"""
RSSI data collection from Linux WiFi interfaces.

Provides two concrete collectors:
    - LinuxWifiCollector: reads real RSSI from /proc/net/wireless and iw commands
    - SimulatedCollector: produces deterministic synthetic signals for testing

Both share the same WifiSample dataclass and thread-safe ring buffer.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Protocol, Union

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WifiSample:
    """A single WiFi measurement sample."""

    timestamp: float          # UNIX epoch seconds (time.time())
    rssi_dbm: float           # Received signal strength in dBm
    noise_dbm: float          # Noise floor in dBm
    link_quality: float       # Link quality 0-1 (normalised)
    tx_bytes: int             # Cumulative TX bytes
    rx_bytes: int             # Cumulative RX bytes
    retry_count: int          # Cumulative retry count
    interface: str            # WiFi interface name


# ---------------------------------------------------------------------------
# Thread-safe ring buffer
# ---------------------------------------------------------------------------

class RingBuffer:
    """Thread-safe fixed-size ring buffer for WifiSample objects."""

    def __init__(self, max_size: int) -> None:
        self._buf: Deque[WifiSample] = deque(maxlen=max_size)
        self._lock = threading.Lock()

    def append(self, sample: WifiSample) -> None:
        with self._lock:
            self._buf.append(sample)

    def get_all(self) -> List[WifiSample]:
        """Return a snapshot of all samples (oldest first)."""
        with self._lock:
            return list(self._buf)

    def get_last_n(self, n: int) -> List[WifiSample]:
        """Return the most recent *n* samples."""
        with self._lock:
            items = list(self._buf)
            return items[-n:] if n < len(items) else items

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


# ---------------------------------------------------------------------------
# Collector protocol
# ---------------------------------------------------------------------------

class WifiCollector(Protocol):
    """Protocol that all WiFi collectors must satisfy."""

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def get_samples(self, n: Optional[int] = None) -> List[WifiSample]: ...
    @property
    def sample_rate_hz(self) -> float: ...


# ---------------------------------------------------------------------------
# Linux WiFi collector (real hardware)
# ---------------------------------------------------------------------------

class LinuxWifiCollector:
    """
    Collects real RSSI data from a Linux WiFi interface.

    Data sources:
        - /proc/net/wireless  (RSSI, noise, link quality)
        - iw dev <iface> station dump  (TX/RX bytes, retry count)

    Parameters
    ----------
    interface : str
        WiFi interface name, e.g. ``"wlan0"``.
    sample_rate_hz : float
        Target sampling rate in Hz (default 10).
    buffer_seconds : int
        How many seconds of history to keep in the ring buffer (default 120).
    """

    def __init__(
        self,
        interface: str = "wlan0",
        sample_rate_hz: float = 10.0,
        buffer_seconds: int = 120,
    ) -> None:
        self._interface = interface
        self._rate = sample_rate_hz
        self._buffer = RingBuffer(max_size=int(sample_rate_hz * buffer_seconds))
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # -- public API ----------------------------------------------------------

    @property
    def sample_rate_hz(self) -> float:
        return self._rate

    def start(self) -> None:
        """Start the background sampling thread."""
        if self._running:
            return
        self._validate_interface()
        self._running = True
        self._thread = threading.Thread(
            target=self._sample_loop, daemon=True, name="wifi-rssi-collector"
        )
        self._thread.start()
        logger.info(
            "LinuxWifiCollector started on %s at %.1f Hz",
            self._interface,
            self._rate,
        )

    def stop(self) -> None:
        """Stop the background sampling thread."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("LinuxWifiCollector stopped")

    def get_samples(self, n: Optional[int] = None) -> List[WifiSample]:
        """
        Return collected samples.

        Parameters
        ----------
        n : int or None
            If given, return only the most recent *n* samples.
        """
        if n is not None:
            return self._buffer.get_last_n(n)
        return self._buffer.get_all()

    def collect_once(self) -> WifiSample:
        """Collect a single sample right now (blocking)."""
        return self._read_sample()

    # -- availability check --------------------------------------------------

    @classmethod
    def is_available(cls, interface: str = "wlan0") -> tuple[bool, str]:
        """Check if Linux WiFi collection is possible without raising.

        Returns
        -------
        (available, reason) : tuple[bool, str]
            ``available`` is True when /proc/net/wireless exists and lists
            the requested interface.  ``reason`` is a human-readable
            explanation when unavailable.
        """
        if not os.path.exists("/proc/net/wireless"):
            return False, (
                "/proc/net/wireless not found. "
                "This environment has no Linux wireless subsystem "
                "(common in Docker, WSL, or headless servers)."
            )
        try:
            with open("/proc/net/wireless", "r") as f:
                content = f.read()
        except OSError as exc:
            return False, f"Cannot read /proc/net/wireless: {exc}"

        if interface not in content:
            names = cls._parse_interface_names(content)
            return False, (
                f"Interface '{interface}' not listed in /proc/net/wireless. "
                f"Available: {names or '(none)'}. "
                f"Ensure the interface is up and associated with an AP."
            )
        return True, "ok"

    # -- internals -----------------------------------------------------------

    def _validate_interface(self) -> None:
        """Check that the interface exists on this machine."""
        available, reason = self.is_available(self._interface)
        if not available:
            raise RuntimeError(reason)

    @staticmethod
    def _parse_interface_names(proc_content: str) -> List[str]:
        """Extract interface names from /proc/net/wireless content."""
        names: List[str] = []
        for line in proc_content.splitlines()[2:]:  # skip header lines
            parts = line.split(":")
            if len(parts) >= 2:
                names.append(parts[0].strip())
        return names

    def _sample_loop(self) -> None:
        interval = 1.0 / self._rate
        while self._running:
            t0 = time.monotonic()
            try:
                sample = self._read_sample()
                self._buffer.append(sample)
            except Exception:
                logger.exception("Error reading WiFi sample")
            elapsed = time.monotonic() - t0
            sleep_time = max(0.0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read_sample(self) -> WifiSample:
        """Read one sample from the OS."""
        rssi, noise, quality = self._read_proc_wireless()
        tx_bytes, rx_bytes, retries = self._read_iw_station()
        return WifiSample(
            timestamp=time.time(),
            rssi_dbm=rssi,
            noise_dbm=noise,
            link_quality=quality,
            tx_bytes=tx_bytes,
            rx_bytes=rx_bytes,
            retry_count=retries,
            interface=self._interface,
        )

    def _read_proc_wireless(self) -> tuple[float, float, float]:
        """Parse /proc/net/wireless for the configured interface."""
        try:
            with open("/proc/net/wireless", "r") as f:
                for line in f:
                    if self._interface in line:
                        # Format: iface: status quality signal noise ...
                        parts = line.split()
                        # parts[0] = "wlan0:", parts[2]=quality, parts[3]=signal, parts[4]=noise
                        quality_raw = float(parts[2].rstrip("."))
                        signal_raw = float(parts[3].rstrip("."))
                        noise_raw = float(parts[4].rstrip("."))
                        # Normalise quality to 0..1 (max is typically 70)
                        quality = min(1.0, max(0.0, quality_raw / 70.0))
                        return signal_raw, noise_raw, quality
        except (FileNotFoundError, IndexError, ValueError) as exc:
            raise RuntimeError(
                f"Failed to read /proc/net/wireless for {self._interface}: {exc}"
            ) from exc
        raise RuntimeError(
            f"Interface {self._interface} not found in /proc/net/wireless"
        )

    def _read_iw_station(self) -> tuple[int, int, int]:
        """Run ``iw dev <iface> station dump`` and parse TX/RX/retries."""
        try:
            result = subprocess.run(
                ["iw", "dev", self._interface, "station", "dump"],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            text = result.stdout

            tx_bytes = self._extract_int(text, r"tx bytes:\s*(\d+)")
            rx_bytes = self._extract_int(text, r"rx bytes:\s*(\d+)")
            retries = self._extract_int(text, r"tx retries:\s*(\d+)")
            return tx_bytes, rx_bytes, retries
        except (FileNotFoundError, subprocess.TimeoutExpired):
            # iw not installed or timed out -- degrade gracefully
            return 0, 0, 0

    @staticmethod
    def _extract_int(text: str, pattern: str) -> int:
        m = re.search(pattern, text)
        return int(m.group(1)) if m else 0


# ---------------------------------------------------------------------------
# Simulated collector (deterministic, for testing)
# ---------------------------------------------------------------------------

class SimulatedCollector:
    """
    Deterministic simulated WiFi collector for testing.

    Generates a synthetic RSSI signal composed of:
        - A constant baseline (-50 dBm default)
        - An optional sinusoidal component (configurable frequency/amplitude)
        - Optional step-change injection (for change-point testing)
        - Deterministic noise from a seeded PRNG

    This is explicitly a test/development tool and makes no attempt to
    appear as real hardware.

    Parameters
    ----------
    seed : int
        Random seed for deterministic output.
    sample_rate_hz : float
        Target sampling rate in Hz (default 10).
    buffer_seconds : int
        Ring buffer capacity in seconds (default 120).
    baseline_dbm : float
        RSSI baseline in dBm (default -50).
    sine_freq_hz : float
        Frequency of the sinusoidal RSSI component (default 0.3 Hz, breathing band).
    sine_amplitude_dbm : float
        Amplitude of the sinusoidal component (default 2.0 dBm).
    noise_std_dbm : float
        Standard deviation of additive Gaussian noise (default 0.5 dBm).
    step_change_at : float or None
        If set, inject a step change of ``step_change_dbm`` at this time offset
        (seconds from start).
    step_change_dbm : float
        Magnitude of the step change (default -10 dBm).
    """

    def __init__(
        self,
        seed: int = 42,
        sample_rate_hz: float = 10.0,
        buffer_seconds: int = 120,
        baseline_dbm: float = -50.0,
        sine_freq_hz: float = 0.3,
        sine_amplitude_dbm: float = 2.0,
        noise_std_dbm: float = 0.5,
        step_change_at: Optional[float] = None,
        step_change_dbm: float = -10.0,
    ) -> None:
        self._rate = sample_rate_hz
        self._buffer = RingBuffer(max_size=int(sample_rate_hz * buffer_seconds))
        self._rng = np.random.default_rng(seed)

        self._baseline = baseline_dbm
        self._sine_freq = sine_freq_hz
        self._sine_amp = sine_amplitude_dbm
        self._noise_std = noise_std_dbm
        self._step_at = step_change_at
        self._step_dbm = step_change_dbm

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._start_time: float = 0.0
        self._sample_index: int = 0

    # -- public API ----------------------------------------------------------

    @property
    def sample_rate_hz(self) -> float:
        return self._rate

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._start_time = time.time()
        self._sample_index = 0
        self._thread = threading.Thread(
            target=self._sample_loop, daemon=True, name="sim-rssi-collector"
        )
        self._thread.start()
        logger.info("SimulatedCollector started at %.1f Hz (seed reused from init)", self._rate)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def get_samples(self, n: Optional[int] = None) -> List[WifiSample]:
        if n is not None:
            return self._buffer.get_last_n(n)
        return self._buffer.get_all()

    def generate_samples(self, duration_seconds: float) -> List[WifiSample]:
        """
        Generate a batch of samples without the background thread.

        Useful for unit tests that need a known signal without timing jitter.

        Parameters
        ----------
        duration_seconds : float
            How many seconds of signal to produce.

        Returns
        -------
        list of WifiSample
        """
        n_samples = int(duration_seconds * self._rate)
        samples: List[WifiSample] = []
        base_time = time.time()
        for i in range(n_samples):
            t = i / self._rate
            sample = self._make_sample(base_time + t, t, i)
            samples.append(sample)
        return samples

    # -- internals -----------------------------------------------------------

    def _sample_loop(self) -> None:
        interval = 1.0 / self._rate
        while self._running:
            t0 = time.monotonic()
            now = time.time()
            t_offset = now - self._start_time
            sample = self._make_sample(now, t_offset, self._sample_index)
            self._buffer.append(sample)
            self._sample_index += 1
            elapsed = time.monotonic() - t0
            sleep_time = max(0.0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _make_sample(self, timestamp: float, t_offset: float, index: int) -> WifiSample:
        """Build one deterministic sample."""
        # Sinusoidal component
        sine = self._sine_amp * math.sin(2.0 * math.pi * self._sine_freq * t_offset)

        # Deterministic Gaussian noise (uses the seeded RNG)
        noise = self._rng.normal(0.0, self._noise_std)

        # Step change
        step = 0.0
        if self._step_at is not None and t_offset >= self._step_at:
            step = self._step_dbm

        rssi = self._baseline + sine + noise + step

        return WifiSample(
            timestamp=timestamp,
            rssi_dbm=float(rssi),
            noise_dbm=-95.0,
            link_quality=max(0.0, min(1.0, (rssi + 100.0) / 60.0)),
            tx_bytes=index * 1500,
            rx_bytes=index * 3000,
            retry_count=max(0, index // 100),
            interface="sim0",
        )


# ---------------------------------------------------------------------------
# Windows WiFi collector (real hardware via netsh)
# ---------------------------------------------------------------------------

class WindowsWifiCollector:
    """
    Collects real RSSI data from a Windows WiFi interface.

    Data source: ``netsh wlan show interfaces`` which provides RSSI in dBm,
    signal quality percentage, channel, band, and connection state.

    Parameters
    ----------
    interface : str
        WiFi interface name (default ``"Wi-Fi"``).  Must match the ``Name``
        field shown by ``netsh wlan show interfaces``.
    sample_rate_hz : float
        Target sampling rate in Hz (default 2.0).  Windows ``netsh`` is slow
        (~200-400ms per call) so rates above 2 Hz may not be achievable.
    buffer_seconds : int
        Ring buffer capacity in seconds (default 120).
    """

    def __init__(
        self,
        interface: str = "Wi-Fi",
        sample_rate_hz: float = 2.0,
        buffer_seconds: int = 120,
    ) -> None:
        self._interface = interface
        self._rate = sample_rate_hz
        self._buffer = RingBuffer(max_size=int(sample_rate_hz * buffer_seconds))
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cumulative_tx: int = 0
        self._cumulative_rx: int = 0

    # -- public API ----------------------------------------------------------

    @property
    def sample_rate_hz(self) -> float:
        return self._rate

    def start(self) -> None:
        if self._running:
            return
        self._validate_interface()
        self._running = True
        self._thread = threading.Thread(
            target=self._sample_loop, daemon=True, name="win-rssi-collector"
        )
        self._thread.start()
        logger.info(
            "WindowsWifiCollector started on '%s' at %.1f Hz",
            self._interface,
            self._rate,
        )

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("WindowsWifiCollector stopped")

    def get_samples(self, n: Optional[int] = None) -> List[WifiSample]:
        if n is not None:
            return self._buffer.get_last_n(n)
        return self._buffer.get_all()

    def collect_once(self) -> WifiSample:
        return self._read_sample()

    # -- internals -----------------------------------------------------------

    def _validate_interface(self) -> None:
        try:
            result = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True, text=True, timeout=5.0,
            )
            if self._interface not in result.stdout:
                raise RuntimeError(
                    f"WiFi interface '{self._interface}' not found. "
                    f"Check 'netsh wlan show interfaces' for the correct name."
                )
            if "disconnected" in result.stdout.lower().split(self._interface.lower())[1][:200]:
                raise RuntimeError(
                    f"WiFi interface '{self._interface}' is disconnected. "
                    f"Connect to a WiFi network first."
                )
        except FileNotFoundError:
            raise RuntimeError(
                "netsh not found. This collector requires Windows."
            )

    def _sample_loop(self) -> None:
        interval = 1.0 / self._rate
        while self._running:
            t0 = time.monotonic()
            try:
                sample = self._read_sample()
                self._buffer.append(sample)
            except Exception:
                logger.exception("Error reading WiFi sample")
            elapsed = time.monotonic() - t0
            sleep_time = max(0.0, interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _read_sample(self) -> WifiSample:
        result = subprocess.run(
            ["netsh", "wlan", "show", "interfaces"],
            capture_output=True, text=True, timeout=5.0,
        )
        rssi = -80.0
        signal_pct = 0.0

        for line in result.stdout.splitlines():
            stripped = line.strip()
            # "Rssi" line contains the raw dBm value (available on Win10+)
            if stripped.lower().startswith("rssi"):
                try:
                    rssi = float(stripped.split(":")[1].strip())
                except (IndexError, ValueError):
                    pass
            # "Signal" line contains percentage (always available)
            elif stripped.lower().startswith("signal"):
                try:
                    pct_str = stripped.split(":")[1].strip().rstrip("%")
                    signal_pct = float(pct_str)
                    # If RSSI line was missing, estimate from percentage
                    # Signal% roughly maps: 100% ≈ -30 dBm, 0% ≈ -90 dBm
                except (IndexError, ValueError):
                    pass

        # Normalise link quality from signal percentage
        link_quality = signal_pct / 100.0

        # Estimate noise floor (Windows doesn't expose it directly)
        noise_dbm = -95.0

        # Track cumulative bytes (not available from netsh; increment synthetic counter)
        self._cumulative_tx += 1500
        self._cumulative_rx += 3000

        return WifiSample(
            timestamp=time.time(),
            rssi_dbm=rssi,
            noise_dbm=noise_dbm,
            link_quality=link_quality,
            tx_bytes=self._cumulative_tx,
            rx_bytes=self._cumulative_rx,
            retry_count=0,
            interface=self._interface,
        )


# ---------------------------------------------------------------------------
# macOS Swift helper compilation (shared by the macOS collectors)
# ---------------------------------------------------------------------------

def _compile_mac_wifi(swift_src: str, swift_bin: str) -> None:
    """Compile ``mac_wifi.swift`` to ``swift_bin`` if the binary is missing.

    Raises ``RuntimeError`` with an actionable message when ``swiftc`` is not
    installed (Xcode Command Line Tools) or compilation fails.
    """
    if os.path.exists(swift_bin):
        return
    logger.info("Compiling mac_wifi.swift to %s", swift_bin)
    try:
        subprocess.run(
            ["swiftc", "-O", "-framework", "CoreWLAN", "-framework", "Foundation",
             "-o", swift_bin, swift_src],
            check=True, capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Failed to compile macOS WiFi utility: {e.stderr.decode('utf-8', 'replace')}"
        )
    except FileNotFoundError:
        raise RuntimeError(
            "swiftc is not installed. Install Xcode Command Line Tools "
            "(`xcode-select --install`) to use native macOS WiFi sensing."
        )


# ---------------------------------------------------------------------------
# macOS WiFi collector (real hardware via Swift CoreWLAN utility)
# ---------------------------------------------------------------------------

class MacosWifiCollector:
    """
    Collects real RSSI data from a macOS WiFi interface using a Swift utility.

    Data source: A small compiled Swift binary (`mac_wifi`) that polls the
    CoreWLAN `CWWiFiClient.shared().interface()` at a high rate.
    """

    def __init__(
        self,
        sample_rate_hz: float = 10.0,
        buffer_seconds: int = 120,
    ) -> None:
        self._rate = sample_rate_hz
        self._buffer = RingBuffer(max_size=int(sample_rate_hz * buffer_seconds))
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._process: Optional[subprocess.Popen] = None
        self._interface = "en0"  # CoreWLAN automatically targets the active Wi-Fi interface

        # Compile the Swift utility if the binary doesn't exist
        import os
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.swift_src = os.path.join(base_dir, "mac_wifi.swift")
        self.swift_bin = os.path.join(base_dir, "mac_wifi")

    # -- public API ----------------------------------------------------------

    @property
    def sample_rate_hz(self) -> float:
        return self._rate

    def start(self) -> None:
        if self._running:
            return

        # Ensure the Swift helper binary exists (compiles on first use).
        _compile_mac_wifi(self.swift_src, self.swift_bin)

        self._running = True
        self._thread = threading.Thread(
            target=self._sample_loop, daemon=True, name="mac-rssi-collector"
        )
        self._thread.start()
        logger.info("MacosWifiCollector started at %.1f Hz", self._rate)

    def stop(self) -> None:
        self._running = False
        if self._process:
            self._process.terminate()
            try:
                self._process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
            self._process = None

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        logger.info("MacosWifiCollector stopped")

    def get_samples(self, n: Optional[int] = None) -> List[WifiSample]:
        if n is not None:
            return self._buffer.get_last_n(n)
        return self._buffer.get_all()

    # -- internals -----------------------------------------------------------

    def _sample_loop(self) -> None:
        import json
        
        # Start the Swift binary
        self._process = subprocess.Popen(
            [self.swift_bin],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1  # Line buffered
        )

        while self._running and self._process and self._process.poll() is None:
            try:
                line = self._process.stdout.readline()
                if not line:
                    continue

                line = line.strip()
                if not line:
                    continue

                if line.startswith("{"):
                    data = json.loads(line)
                    if "error" in data:
                        logger.error("macOS WiFi utility error: %s", data["error"])
                        continue

                    rssi = float(data.get("rssi", -80.0))
                    noise = float(data.get("noise", -95.0))

                    link_quality = max(0.0, min(1.0, (rssi + 100.0) / 60.0))

                    sample = WifiSample(
                        timestamp=time.time(),
                        rssi_dbm=rssi,
                        noise_dbm=noise,
                        link_quality=link_quality,
                        tx_bytes=0,
                        rx_bytes=0,
                        retry_count=0,
                        interface=self._interface,
                    )
                    self._buffer.append(sample)
            except Exception as e:
                logger.error("Error reading macOS WiFi stream: %s", e)
                time.sleep(1.0)

        # Process exited unexpectedly
        if self._running:
            logger.error("macOS WiFi utility exited unexpectedly. Collector stopped.")
            self._running = False


# ---------------------------------------------------------------------------
# macOS multi-AP scan parsing (ADR-022 / ADR-025)
# ---------------------------------------------------------------------------
#
# A multi-AP scan treats every visible BSSID as a "pseudo-subcarrier": each
# access point's RSSI responds differently to human movement based on geometry,
# giving spatial diversity beyond the single connected AP.  The `mac_wifi
# --scan-once` helper emits one JSON object per BSSID; these functions parse it.
# The JSON contract matches the Rust `MacosCoreWlanScanner` (ADR-025).


@dataclass(frozen=True)
class ApObservation:
    """A single per-BSSID observation from a multi-AP scan."""

    bssid: str            # real MAC, or all-zeros when macOS redacts it
    ssid: str
    rssi_dbm: float
    noise_dbm: float
    channel: int
    band: str
    key: str              # stable identity for tracking across scans


def _bssid_is_redacted(bssid: str) -> bool:
    """True when macOS redacted the BSSID (nil / empty / all-zeros)."""
    if not bssid:
        return True
    octets = bssid.split(":")
    return all(o.strip("0") == "" for o in octets)


def ap_key(bssid: str, ssid: str, channel: int) -> str:
    """Stable identity for an AP across scans.

    Uses the real BSSID when available; otherwise falls back to a synthetic
    ``ssid:channel`` key (mirrors the synthetic-BSSID behaviour of the Rust
    adapter). Same-SSID/same-channel APs collapse to one key — documented and
    rare in practice (mesh networks).
    """
    if _bssid_is_redacted(bssid):
        return f"ssid:{ssid}:ch:{channel}"
    return bssid.lower()


def parse_scan_line(line: str) -> Optional[ApObservation]:
    """Parse one JSON line from ``mac_wifi --scan-once``; ``None`` if not a
    valid observation (blank lines, status text, or ``{"error": ...}``)."""
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        data = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or "error" in data or "rssi" not in data:
        return None
    try:
        rssi = float(data["rssi"])
    except (TypeError, ValueError):
        return None
    ssid = str(data.get("ssid", ""))
    bssid = str(data.get("bssid", "00:00:00:00:00:00"))
    try:
        channel = int(data.get("channel", 0))
    except (TypeError, ValueError):
        channel = 0
    try:
        noise = float(data.get("noise", -95.0))
    except (TypeError, ValueError):
        noise = -95.0
    return ApObservation(
        bssid=bssid,
        ssid=ssid,
        rssi_dbm=rssi,
        noise_dbm=noise,
        channel=channel,
        band=str(data.get("band", "")),
        key=ap_key(bssid, ssid, channel),
    )


def parse_scan_output(text: str) -> List[ApObservation]:
    """Parse the full JSON-lines output of one ``mac_wifi --scan-once`` run."""
    results: List[ApObservation] = []
    for line in text.splitlines():
        obs = parse_scan_line(line)
        if obs is not None:
            results.append(obs)
    return results


# ---------------------------------------------------------------------------
# macOS multi-AP collector (CoreWLAN scanForNetworks via Swift helper)
# ---------------------------------------------------------------------------

class MacosMultiApCollector:
    """Multi-AP RSSI collector for macOS (ADR-022 / ADR-025).

    Periodically runs ``mac_wifi --scan-once`` (CoreWLAN ``scanForNetworks``)
    and maintains a per-BSSID ring buffer of :class:`WifiSample`. Each AP is a
    pseudo-subcarrier; the multi-AP aggregator (``sensing.multi_ap``) fuses them.

    CoreWLAN scans take ~2-4s, so the effective rate is ~0.3-0.5 Hz — too slow
    for reliable breathing extraction, but fine for presence/motion over a
    multi-second window.

    Parameters
    ----------
    scan_interval_s : float
        Target seconds between scans (default 2.5; floored at 0.5).
    buffer_seconds : int
        How many seconds of per-AP history to retain (default 120).
    """

    def __init__(
        self,
        scan_interval_s: float = 2.5,
        buffer_seconds: int = 120,
    ) -> None:
        self._interval = max(0.5, scan_interval_s)
        self._maxlen = max(8, int(buffer_seconds / self._interval) + 4)
        self._ap_buffers: Dict[str, RingBuffer] = {}
        self._ap_ssid: Dict[str, str] = {}
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.swift_src = os.path.join(base_dir, "mac_wifi.swift")
        self.swift_bin = os.path.join(base_dir, "mac_wifi")

    @property
    def sample_rate_hz(self) -> float:
        return 1.0 / self._interval

    # -- public API ----------------------------------------------------------

    def scan_once(self) -> List[ApObservation]:
        """Run a single CoreWLAN scan and return one observation per BSSID."""
        _compile_mac_wifi(self.swift_src, self.swift_bin)
        result = subprocess.run(
            [self.swift_bin, "--scan-once"],
            capture_output=True, text=True, timeout=15.0,
        )
        return parse_scan_output(result.stdout)

    def start(self) -> None:
        if self._running:
            return
        _compile_mac_wifi(self.swift_src, self.swift_bin)
        self._running = True
        self._thread = threading.Thread(
            target=self._sample_loop, daemon=True, name="mac-multiap-collector"
        )
        self._thread.start()
        logger.info(
            "MacosMultiApCollector started (scan every %.1fs)", self._interval
        )

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self._interval + 1.0))
            self._thread = None
        logger.info("MacosMultiApCollector stopped")

    def get_ap_samples(self) -> Dict[str, List[WifiSample]]:
        """Per-AP RSSI time series, keyed by stable AP identity."""
        with self._lock:
            return {key: buf.get_all() for key, buf in self._ap_buffers.items()}

    def get_ap_labels(self) -> Dict[str, str]:
        """Map of AP key -> SSID for display."""
        with self._lock:
            return dict(self._ap_ssid)

    def get_samples(self, n: Optional[int] = None) -> List[WifiSample]:
        """Single-series view (strongest AP) for WifiCollector compatibility."""
        aps = self.get_ap_samples()
        if not aps:
            return []
        best = max(
            aps.values(),
            key=lambda s: (len(s), sum(x.rssi_dbm for x in s) / len(s) if s else -200.0),
        )
        return best[-n:] if (n is not None and n < len(best)) else best

    # -- internals -----------------------------------------------------------

    def _sample_loop(self) -> None:
        while self._running:
            t0 = time.monotonic()
            try:
                observations = self.scan_once()
                ts = time.time()
                seen: set[str] = set()
                for obs in observations:
                    if obs.key in seen:
                        continue  # dedupe collapsed APs within one scan
                    seen.add(obs.key)
                    self._append(obs, ts)
            except Exception:
                logger.exception("Error during macOS multi-AP scan")
            elapsed = time.monotonic() - t0
            sleep_time = max(0.0, self._interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def _append(self, obs: ApObservation, ts: float) -> None:
        link_quality = max(0.0, min(1.0, (obs.rssi_dbm + 100.0) / 60.0))
        sample = WifiSample(
            timestamp=ts,
            rssi_dbm=obs.rssi_dbm,
            noise_dbm=obs.noise_dbm,
            link_quality=link_quality,
            tx_bytes=0,
            rx_bytes=0,
            retry_count=0,
            interface=obs.key,
        )
        with self._lock:
            if obs.key not in self._ap_buffers:
                self._ap_buffers[obs.key] = RingBuffer(self._maxlen)
            self._ap_ssid[obs.key] = obs.ssid
            self._ap_buffers[obs.key].append(sample)


# ---------------------------------------------------------------------------
# Collector factory (ADR-049)
# ---------------------------------------------------------------------------

CollectorType = Union[LinuxWifiCollector, WindowsWifiCollector, MacosWifiCollector, SimulatedCollector]


def create_collector(
    preferred: str = "auto",
    interface: str = "wlan0",
    sample_rate_hz: float = 10.0,
) -> CollectorType:
    """Create the best available WiFi collector for the current platform.

    Resolution order (when ``preferred="auto"``):
      1. Platform-native WiFi:
         - Linux: LinuxWifiCollector (requires /proc/net/wireless + active interface)
         - Windows: WindowsWifiCollector (netsh wlan)
         - macOS: MacosWifiCollector (CoreWLAN)
      2. SimulatedCollector (always available)

    This function never raises -- it always returns a usable collector.

    Parameters
    ----------
    preferred : str
        ``"auto"`` for platform detection, or one of ``"linux"``,
        ``"windows"``, ``"macos"``, ``"simulated"`` to force a specific
        collector.
    interface : str
        WiFi interface name (Linux/Windows only).
    sample_rate_hz : float
        Target sampling rate.
    """
    _VALID_PREFERRED = {"auto", "linux", "windows", "macos", "simulated"}
    if preferred not in _VALID_PREFERRED:
        logger.warning(
            "WiFi collector: unknown preferred=%r (valid: %s). Falling back to auto.",
            preferred, ", ".join(sorted(_VALID_PREFERRED)),
        )
        preferred = "auto"

    system = platform.system()

    if preferred == "auto":
        if system == "Linux":
            available, reason = LinuxWifiCollector.is_available(interface)
            if available:
                logger.info("WiFi collector: using LinuxWifiCollector on %s", interface)
                return LinuxWifiCollector(interface=interface, sample_rate_hz=sample_rate_hz)
            logger.warning("WiFi collector: LinuxWifiCollector unavailable (%s).", reason)
        elif system == "Windows":
            try:
                win_iface = interface if interface != "wlan0" else "Wi-Fi"
                collector = WindowsWifiCollector(interface=win_iface, sample_rate_hz=min(sample_rate_hz, 2.0))
                collector.collect_once()
                logger.info("WiFi collector: using WindowsWifiCollector on '%s'", interface)
                return collector
            except Exception as exc:
                logger.warning("WiFi collector: WindowsWifiCollector unavailable (%s).", exc)
        elif system == "Darwin":
            try:
                collector = MacosWifiCollector(sample_rate_hz=sample_rate_hz)
                logger.info("WiFi collector: using MacosWifiCollector")
                return collector
            except Exception as exc:
                logger.warning("WiFi collector: MacosWifiCollector unavailable (%s).", exc)
    elif preferred == "linux":
        return LinuxWifiCollector(interface=interface, sample_rate_hz=sample_rate_hz)
    elif preferred == "windows":
        return WindowsWifiCollector(interface=interface, sample_rate_hz=min(sample_rate_hz, 2.0))
    elif preferred == "macos":
        return MacosWifiCollector(sample_rate_hz=sample_rate_hz)
    elif preferred == "simulated":
        return SimulatedCollector(seed=42, sample_rate_hz=sample_rate_hz)

    logger.info(
        "WiFi collector: falling back to SimulatedCollector. "
        "For real sensing, connect ESP32 nodes via UDP:5005 or install platform WiFi drivers."
    )
    return SimulatedCollector(seed=42, sample_rate_hz=sample_rate_hz)
