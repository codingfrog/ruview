import Foundation
import CoreWLAN

// mac_wifi — macOS WiFi sensing helper for WiFi-DensePose (ADR-013 / ADR-025).
//
// Two modes:
//
//   (no args)     Single-AP fast-poll stream. Emits one JSON line per ~0.1s for
//                 the *connected* interface:
//                   {"timestamp": 1234567.89, "rssi": -50, "noise": -90, "tx_rate": 866.0}
//                 Used by MacosWifiCollector (single-AP, ~10 Hz).
//
//   --scan-once   Multi-AP scan. Performs one CoreWLAN scanForNetworks() and
//                 emits one JSON line per visible BSSID, then exits:
//                   {"ssid":"Net","bssid":"aa:bb:cc:dd:ee:ff","rssi":-52,"noise":-90,"channel":36,"band":"5GHz"}
//                 Used by MacosMultiApCollector (Python) and MacosCoreWlanScanner
//                 (Rust, ADR-025). Each visible AP acts as a pseudo-subcarrier.
//
// Notes:
//   - scanForNetworks() takes ~2-4s and requires Location Services for real
//     BSSIDs; without it macOS redacts bssid to nil/zeros (we emit zeros and let
//     the consumer derive a stable pseudo-BSSID from ssid:channel).
//   - noise is interface-level (CoreWLAN does not report per-network noise).

func bandString(_ channel: Int) -> String {
    if channel >= 1 && channel <= 14 { return "2.4GHz" }
    if channel >= 32 && channel <= 177 { return "5GHz" }
    return "6GHz"
}

// Minimal JSON string escaping for SSIDs (which can contain quotes/backslashes).
func jsonEscape(_ s: String) -> String {
    return s.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
}

func scanOnce() {
    guard let interface = CWWiFiClient.shared().interface() else {
        fputs("{\"error\": \"No WiFi interface found\"}\n", stderr)
        exit(1)
    }

    let noise = interface.noiseMeasurement()

    do {
        let networks = try interface.scanForNetworks(withSSID: nil)
        for net in networks {
            let ssid = jsonEscape(net.ssid ?? "")
            let bssid = net.bssid ?? "00:00:00:00:00:00"
            let rssi = net.rssiValue
            let channel = net.wlanChannel?.channelNumber ?? 0
            let band = bandString(channel)
            print("{\"ssid\":\"\(ssid)\",\"bssid\":\"\(bssid)\",\"rssi\":\(rssi),\"noise\":\(noise),\"channel\":\(channel),\"band\":\"\(band)\"}")
        }
    } catch {
        fputs("{\"error\": \"scan failed: \(error.localizedDescription)\"}\n", stderr)
        exit(1)
    }
}

// Single-AP fast-poll stream (default mode).
func stream() {
    guard let interface = CWWiFiClient.shared().interface() else {
        fputs("{\"error\": \"No WiFi interface found\"}\n", stderr)
        exit(1)
    }

    // Flush stdout automatically to prevent buffering issues with Python subprocess
    setbuf(stdout, nil)

    // Run at ~10Hz
    let interval: TimeInterval = 0.1

    while true {
        let timestamp = Date().timeIntervalSince1970
        let rssi = interface.rssiValue()
        let noise = interface.noiseMeasurement()
        let txRate = interface.transmitRate()

        let json = """
        {"timestamp": \(timestamp), "rssi": \(rssi), "noise": \(noise), "tx_rate": \(txRate)}
        """
        print(json)

        Thread.sleep(forTimeInterval: interval)
    }
}

// Quick availability check (used by the Rust sensing-server auto-detect).
func probe() {
    if CWWiFiClient.shared().interface() != nil {
        print("{\"available\": true}")
    } else {
        print("{\"available\": false}")
    }
}

func main() {
    let args = CommandLine.arguments
    if args.contains("--probe") {
        probe()
    } else if args.contains("--scan-once") {
        scanOnce()
    } else {
        stream()
    }
}

main()
