// Brahmand — Native Apple CoreLocation Helper (macOS / iOS / visionOS compatible)
// Emits a single compact JSON line matching `brahmand_kernel::location::parse_platform_location_json`
// and exits cleanly without blocking if permission is denied or offline.

import CoreLocation
import Foundation

final class BrahmandLocationDelegate: NSObject, CLLocationManagerDelegate {
    private let manager = CLLocationManager()
    private var finished = false

    func start() {
        manager.delegate = self
        manager.desiredAccuracy = kCLLocationAccuracyKilometer

        let status = manager.authorizationStatus
        if status == .denied || status == .restricted {
            exit(1)
        }
        if status == .notDetermined {
            manager.requestWhenInUseAuthorization()
        }
        manager.requestLocation()

        // Hard non-blocking safety timeout (4.0 s) so app startup is never stalled
        DispatchQueue.main.asyncAfter(deadline: .now() + 4.0) {
            if !self.finished {
                exit(1)
            }
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        let status = manager.authorizationStatus
        if status == .denied || status == .restricted {
            exit(1)
        } else if status == .authorized || status == .authorizedAlways {
            manager.requestLocation()
        }
    }

    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        guard !finished, let loc = locations.last else { return }
        finished = true

        let tz = TimeZone.current
        let offMin = tz.secondsFromGMT() / 60
        let abbr = tz.abbreviation() ?? "LOCAL"
        let payload: [String: Any] = [
            "lat": loc.coordinate.latitude,
            "lon": loc.coordinate.longitude,
            "alt": max(loc.altitude, 0.0),
            "accuracy_m": max(loc.horizontalAccuracy, 0.0),
            "iana_timezone": tz.identifier,
            "utc_offset_minutes": offMin,
            "tz_abbr": abbr,
            "source": "CoreLocation"
        ]
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
           let line = String(data: data, encoding: .utf8) {
            print(line)
            fflush(stdout)
            exit(0)
        }
        exit(1)
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        if !finished {
            exit(1)
        }
    }
}

let delegate = BrahmandLocationDelegate()
delegate.start()
RunLoop.main.run()
