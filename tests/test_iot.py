"""Tests for optional Arduino IoT sensor parsing module."""

from __future__ import annotations

from iot.arduino_sensors import ArduinoSensorBridge


def test_soil_moisture_and_hcsr04_parsing():
    bridge = ArduinoSensorBridge()
    dry = bridge.parse_soil_moisture(950)
    assert dry.moisture_percent < 30.0
    assert "Dry" in dry.irrigation_status

    optimal = bridge.parse_soil_moisture(640)
    assert 30.0 <= optimal.moisture_percent <= 70.0

    ultra = bridge.parse_hcsr04_distance(45.25)
    assert ultra.in_valid_range is True
    assert ultra.distance_cm == 45.25

    packet = bridge.parse_serial_payload('{"soil_raw": 520, "distance_cm": 30.5}')
    assert packet.soil_moisture is not None
    assert packet.ultrasonic is not None
    assert packet.ultrasonic.distance_cm == 30.5
