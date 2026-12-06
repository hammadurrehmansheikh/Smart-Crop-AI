"""Optional future Arduino sensor bridge (Soil Moisture + HC-SR04 Ultrasonic).

Designed so the core Smart Crop AI web application has zero runtime dependency
on physical Arduino hardware or pyserial.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class SoilMoistureReading:
    """Normalized soil moisture sensor measurement."""

    raw_analog: int
    moisture_percent: float
    irrigation_status: str


@dataclass(frozen=True)
class UltrasonicReading:
    """HC-SR04 ultrasonic distance measurement in centimeters."""

    distance_cm: float
    in_valid_range: bool


@dataclass(frozen=True)
class FieldTelemetry:
    """Combined Arduino sensor packet."""

    soil_moisture: Optional[SoilMoistureReading]
    ultrasonic: Optional[UltrasonicReading]
    recorded_at: datetime


class ArduinoSensorBridge:
    """Hardware-independent parser and optional serial reader for Arduino sensors."""

    def __init__(self, port: str = "COM3", baud_rate: int = 9600, timeout_sec: float = 2.0) -> None:
        self.port = port
        self.baud_rate = baud_rate
        self.timeout_sec = timeout_sec

    @staticmethod
    def is_serial_available() -> bool:
        """Check whether optional pyserial package is installed."""
        try:
            import serial  # noqa: F401
            return True
        except ImportError:
            return False

    def get_module_status(self) -> Dict[str, Any]:
        """Return diagnostic readiness of the optional IoT module."""
        return {
            "serial_library_available": self.is_serial_available(),
            "configured_port": self.port,
            "baud_rate": self.baud_rate,
            "supported_sensors": ["Soil Moisture Sensor (Analog 0-1023)", "HC-SR04 Ultrasonic Sensor"],
        }

    @staticmethod
    def parse_soil_moisture(raw_analog: int, dry_value: int = 1023, wet_value: int = 260) -> SoilMoistureReading:
        """Convert a 10-bit Arduino analog value into calibrated moisture percentage."""
        clamped = max(wet_value, min(dry_value, int(raw_analog)))
        span = max(dry_value - wet_value, 1)
        moisture_pct = round(((dry_value - clamped) / span) * 100.0, 2)

        if moisture_pct < 30.0:
            status = "Dry - Irrigation Recommended"
        elif moisture_pct <= 70.0:
            status = "Optimal Moisture"
        else:
            status = "Wet - Sufficient Moisture"

        return SoilMoistureReading(
            raw_analog=int(raw_analog),
            moisture_percent=moisture_pct,
            irrigation_status=status,
        )

    @staticmethod
    def parse_hcsr04_distance(distance_cm: float) -> UltrasonicReading:
        """Validate HC-SR04 ultrasonic sensor reading (valid range 2 cm - 400 cm)."""
        val = round(float(distance_cm), 2)
        valid = 2.0 <= val <= 400.0
        return UltrasonicReading(distance_cm=val, in_valid_range=valid)

    def parse_serial_payload(self, line: str) -> FieldTelemetry:
        """Parse a JSON telemetry line emitted by an Arduino microcontroller.

        Expected JSON example: '{"soil_raw": 540, "distance_cm": 42.5}'
        """
        data = json.loads(line.strip())
        soil = (
            self.parse_soil_moisture(int(data["soil_raw"]))
            if "soil_raw" in data and data["soil_raw"] is not None
            else None
        )
        ultra = (
            self.parse_hcsr04_distance(float(data["distance_cm"]))
            if "distance_cm" in data and data["distance_cm"] is not None
            else None
        )
        return FieldTelemetry(
            soil_moisture=soil,
            ultrasonic=ultra,
            recorded_at=datetime.now(timezone.utc),
        )

    def read_once(self) -> Optional[FieldTelemetry]:
        """Attempt a live serial read if pyserial and hardware are available."""
        if not self.is_serial_available():
            return None
        import serial

        with serial.Serial(self.port, self.baud_rate, timeout=self.timeout_sec) as ser:
            raw_line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw_line:
                return None
            return self.parse_serial_payload(raw_line)
