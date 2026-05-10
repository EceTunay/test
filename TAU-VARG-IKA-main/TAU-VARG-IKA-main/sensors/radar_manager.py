"""
radar_manager.py
----------------
Sensor layer for the JSN-SR04T waterproof ultrasonic sensor.
Sits in  autonomous_vehicle/sensors/radar_manager.py

The JSN-SR04T supports two wiring modes set in radar.yaml:
  mode: "gpio"   → classic Trig/Echo pins (Raspberry Pi GPIO)
  mode: "uart"   → single-wire UART at 9600 baud (cleaner, less jitter)
                   Send 0x55, receive 3 bytes: [0xFF, H, L]
                   distance_mm = (H << 8) | L

Role in the system
------------------
  1. Obstacle detection   → publishes close-range warnings
  2. Cone distance fusion → when YOLOv8 (yolo_detector.py) identifies a cone
                            in the camera frame, radar_manager provides the
                            real-world distance to it.
                            sensor_fusion.py merges both signals.

Publishes (via radar_node.py)
  /radar/scan           — raw distance + status
  /radar/obstacles      — obstacles within threshold
  /radar/cone_distances — distance stamps for fusion with YOLO detections
  /radar/status         — JSON health heartbeat
"""

from __future__ import annotations

import time
import math
import logging
import threading
import statistics
from dataclasses import dataclass, field
from typing import List, Optional, Callable

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class UltrasonicReading:
    """
    Single distance measurement from the JSN-SR04T.
    The sensor has no angle info — it always points forward.
    """
    distance_m: float          # metres
    timestamp:  float = field(default_factory=time.time)
    valid:      bool  = True   # False if echo timed out / out of range

    # JSN-SR04T rated range: 0.20 m – 4.50 m
    MIN_RANGE_M = 0.20
    MAX_RANGE_M = 4.50


@dataclass
class ConeDistanceStamp:
    """
    Distance reading paired with a YOLO detection timestamp so
    sensor_fusion.py can match radar distance to a cone bounding box.
    """
    distance_m:       float
    radar_timestamp:  float
    yolo_frame_id:    int   = -1   # set by sensor_fusion after matching
    confidence:       float = 0.0  # copied from YOLO detection


# ─────────────────────────────────────────────
# Main manager
# ─────────────────────────────────────────────

class RadarManager:
    """
    Hardware interface for the JSN-SR04T ultrasonic sensor.

    Usage (from radar_node.py)
    --------------------------
    cfg = load_yaml("config/radar.yaml")
    mgr = RadarManager(cfg)
    mgr.start()

    reading = mgr.get_distance()          # ← matches UML: getDistance()
    mgr.register_reading_callback(my_fn)
    mgr.stop()
    """

    def __init__(self, config: dict):
        self.cfg = config

        sensor_cfg = config.get("sensor", {})
        self._mode:     str   = sensor_cfg.get("mode",      "uart")
        self._port:     str   = sensor_cfg.get("port",      "/dev/ttyUSB0")
        self._baudrate: int   = sensor_cfg.get("baudrate",  9600)
        self._timeout:  float = sensor_cfg.get("timeout_s", 0.5)

        # GPIO pins (only used in gpio mode)
        self._trig_pin: int = sensor_cfg.get("trig_pin", 23)
        self._echo_pin: int = sensor_cfg.get("echo_pin", 24)

        # Filtering
        filt = config.get("filter", {})
        self._min_range:    float = filt.get("min_range_m",   0.20)
        self._max_range:    float = filt.get("max_range_m",   4.50)
        self._window_size:  int   = filt.get("moving_avg_k",  5)

        # Obstacle / cone config
        obs_cfg  = config.get("obstacle", {})
        self._obstacle_threshold_m: float = obs_cfg.get("threshold_m", 1.5)

        # Runtime
        self._running  = False
        self._thread:  Optional[threading.Thread] = None
        self._lock     = threading.Lock()
        self._latest:  Optional[UltrasonicReading] = None
        self._callbacks: List[Callable[[UltrasonicReading], None]] = []

        # Filter State
        self._history: List[float] = []
        self._invalid_count: int = 0
        self._max_invalid_before_clear: int = 5  # Clear history if sensor is blocked

        # Hardware handles
        self._serial  = None   # uart mode
        self._GPIO    = None   # gpio mode

        #Expected thread name
        self._thread_name: str = "radar_poll"

        logger.info(f"[RadarManager] JSN-SR04T init — mode: {self._mode}")

    # ── Public API ────────────────────────────────────────────────────────

    def start(self) -> None:
        self._connect_sensor()
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True,
                                        name="radar_poll")
        self._thread.start()
        logger.info("[RadarManager] Polling started.")

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        self._disconnect_sensor()
        logger.info("[RadarManager] Stopped.")

    def getDistance(self) -> Optional[UltrasonicReading]:
        """
        UML: RadarManager.getDistance()
        Returns the latest filtered distance reading from the JSN-SR04T.
        """
        with self._lock:
            return self._latest

    def get_latest_reading(self) -> Optional[UltrasonicReading]:
        return self.getDistance()

    def register_reading_callback(
        self, fn: Callable[[UltrasonicReading], None]
    ) -> None:
        self._callbacks.append(fn)

    # ── Sensor connection ─────────────────────────────────────────────────

    def _connect_sensor(self) -> None:
        if self._mode == "uart":
            self._connect_uart()
        elif self._mode == "gpio":
            self._connect_gpio()
        elif self._mode == "mock":
            logger.warning("[RadarManager] MOCK mode — no hardware needed.")
        else:
            raise ValueError(f"Unknown sensor mode: {self._mode}")

    def _disconnect_sensor(self) -> None:
        if self._serial:
            try:
                self._serial.close()
            # SerialException is actually a OSError.Used for to not get a (scope) or AttributeError
            except (OSError, AttributeError) as e:
                logger.debug(f"[RadarManager] UART kapatılırken uyarı: {e}")
            self._serial = None

        if self._GPIO:
            try:
                self._GPIO.cleanup()
            # RPi.GPIO.cleanup() gives RuntimeError
            except RuntimeError as e:
                logger.debug(f"[RadarManager] GPIO pinleri temizlenirken uyarı: {e}")
            self._GPIO = None

    # ── UART mode (recommended for JSN-SR04T) ────────────────────────────

    def _connect_uart(self) -> None:
        try:
            import serial
            self._serial = serial.Serial(
                port=self._port,
                baudrate=self._baudrate,
                timeout=self._timeout,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
            )
            logger.info(f"[RadarManager] UART open on {self._port} @ {self._baudrate}")
        except ImportError:
            raise ImportError("pyserial not installed. Run: pip install pyserial")

    def _read_uart(self) -> Optional[UltrasonicReading]:
        try:
            import serial  # To not get scope problems

            self._serial.reset_input_buffer()
            self._serial.write(bytes([0x55]))

            response = self._serial.read(3)
            if len(response) != 3:
                return UltrasonicReading(distance_m=0.0, valid=False)

            if response[0] != 0xFF:
                return UltrasonicReading(distance_m=0.0, valid=False)

            distance_mm = (response[1] << 8) | response[2]
            distance_m = distance_mm / 1000.0
            return UltrasonicReading(distance_m=distance_m, valid=True)

        except ImportError:
            logger.error("[RadarManager] pyserial kütüphanesi eksik.")
            return UltrasonicReading(distance_m=0.0, valid=False)
        except serial.SerialException as e:  # Currently knows serial
            logger.error(f"[RadarManager] UART read error: {e}")
            return UltrasonicReading(distance_m=0.0, valid=False)
        except Exception as e:
            logger.error(f"[RadarManager] Unexpected error during UART read: {e}")
            return UltrasonicReading(distance_m=0.0, valid=False)

    # ── GPIO mode (fallback) ──────────────────────────────────────────────

    def _connect_gpio(self) -> None:
        try:
            import RPi.GPIO as GPIO
            self._GPIO = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self._trig_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self._echo_pin, GPIO.IN)
            logger.info(f"[RadarManager] GPIO ready — TRIG={self._trig_pin} ECHO={self._echo_pin}")
        except ImportError:
            raise ImportError("RPi.GPIO not available. Use UART mode or run on Raspberry Pi.")

    def _read_gpio(self) -> Optional[UltrasonicReading]:
        GPIO = self._GPIO

        GPIO.output(self._trig_pin, GPIO.HIGH)
        time.sleep(0.00001)
        GPIO.output(self._trig_pin, GPIO.LOW)

        deadline = time.time() + self._timeout
        t_start = t_end = time.time()

        while GPIO.input(self._echo_pin) == GPIO.LOW:
            t_start = time.time()
            if t_start > deadline:
                return UltrasonicReading(distance_m=0.0, valid=False)

        while GPIO.input(self._echo_pin) == GPIO.HIGH:
            t_end = time.time()
            if t_end > deadline:
                return UltrasonicReading(distance_m=0.0, valid=False)

        distance_m = (t_end - t_start) * 343.0 / 2.0
        return UltrasonicReading(distance_m=distance_m, valid=True)

    # ── Mock mode ─────────────────────────────────────────────────────────
    def _read_mock(self) -> UltrasonicReading:
        t = time.time() % 15.0
        if t < 7.0:
            d = 3.0 - (2.5 * (t / 7.0)) + 0.02 * math.sin(t * 10)
        else:
            d = 5.0
        return UltrasonicReading(distance_m=round(d, 3), valid=True)

    # ── Read dispatcher ───────────────────────────────────────────────────

    def _read_raw(self) -> Optional[UltrasonicReading]:
        if self._mode == "uart":
            return self._read_uart()
        elif self._mode == "gpio":
            return self._read_gpio()
        else:
            return self._read_mock()

    # ── Background poll loop ──────────────────────────────────────────────

    def _poll_loop(self) -> None:
        cycle_time = 0.05  # 50ms (20Hz) - Optimal for acoustic settling

        while self._running:
            try:
                start_time = time.time()
                raw = self._read_raw()

                if raw is not None:
                    filtered = self._apply_filter(raw)
                    with self._lock:
                        self._latest = filtered

                    # Fire callbacks safely
                    for cb in self._callbacks:
                        try:
                            cb(filtered)
                        except Exception as e:
                            logger.error(f"[RadarManager] Callback error: {e}")

                # Maintain strict polling rate and avoid busy-wait
                elapsed = time.time() - start_time
                if elapsed < cycle_time:
                    time.sleep(cycle_time - elapsed)

            except Exception as e:
                logger.error(f"[RadarManager] Poll loop error: {e}")
                time.sleep(cycle_time) # Prevent rapid failure spinning

    # ── Filtering ─────────────────────────────────────────────────────────

    def _apply_filter(self, reading: UltrasonicReading) -> UltrasonicReading:
        """
        1. Range gate
        2. Stale history clearance
        3. Median filter (robust against ultrasonic outliers)
        """
        if not (self._min_range <= reading.distance_m <= self._max_range):
            reading.valid = False
            self._invalid_count += 1
            if self._invalid_count >= self._max_invalid_before_clear:
                self._history.clear()
            return reading

        # Valid reading, reset counter
        self._invalid_count = 0

        self._history.append(reading.distance_m)
        if len(self._history) > self._window_size:
            self._history.pop(0)

        # Use median instead of mean for better outlier rejection
        reading.distance_m = statistics.median(self._history)
        return reading

    # ── Obstacle detection ────────────────────────────────────────────────

    def is_obstacle_present(self, reading: UltrasonicReading) -> bool:
        return reading.valid and reading.distance_m <= self._obstacle_threshold_m

    # ── Cone fusion support ───────────────────────────────────────────────

    def get_cone_distance_stamp(self) -> Optional[ConeDistanceStamp]:
        reading = self.get_latest_reading()
        if reading is None or not reading.valid:
            return None
        return ConeDistanceStamp(
            distance_m=reading.distance_m,
            radar_timestamp=reading.timestamp,
        )

directions = ("front", "left", "right")

class MultiRadarManager:
    """
    Manages three JSN-SR04T sensors simultaneously: FRONT, LEFT, RIGHT.

    Design principle
    ────────────────
    RadarManager is NOT modified. Each direction gets its own independent
    RadarManager instance with:
      - its own serial port
      - its own background thread  (named  "radar_poll_front" etc.)
      - its own moving-average filter history
      - its own lock and callback list

    This means one sensor crashing or timing out has zero effect on the others.

    Usage (from radar_node.py)
    --------------------------
    cfg  = load_yaml("config/radar.yaml")
    mgr  = MultiRadarManager(cfg)
    mgr.start()

    # Pull latest reading for one direction
    reading = mgr.getDistance("front")    # → UltrasonicReading | None

    # Register direction-aware callback  (called from background threads)
    mgr.register_callback("front", my_fn)    # fn(reading: UltrasonicReading)
    mgr.register_callback_all(my_fn)         # fn(direction: str, reading)

    mgr.stop()

    Config layout expected in radar.yaml
    ─────────────────────────────────────
    sensors:
      front:
        mode: uart
        port: /dev/ttyUSB0
        ...
      left:
        mode: uart
        port: /dev/ttyUSB1
        ...
      right:
        mode: uart
        port: /dev/ttyUSB2
        ...
    filter:      (shared, applied to all three)
      ...
    obstacle:    (shared threshold)
      ...
    """

    def __init__(self, config: dict):

        self._managers: dict[str, RadarManager] = {}

        sensors_cfg = config.get("sensors", {})
        shared_filter = config.get("filter", {})
        shared_obstacle = config.get("obstacle", {})

        for direction in directions:
            sensor_cfg = sensors_cfg.get(direction, {})
            if not sensor_cfg:
                logger.warning(
                    f"[MultiRadarManager] No config for '{direction}' sensor — "
                    f"using mock mode."
                )
                sensor_cfg = {"mode": "mock"}

            # Build a per-sensor config dict that RadarManager understands
            per_sensor_config = {
                "sensor": sensor_cfg,
                "filter": shared_filter,
                "obstacle": shared_obstacle,
            }
            mgr = RadarManager(per_sensor_config)

            # Give each poll thread a direction-specific name for easier debugging
            # We monkey-patch after construction so RadarManager stays unchanged
            mgr._thread_name = f"radar_poll_{direction}"

            self._managers[direction] = mgr
            logger.info(f"[MultiRadarManager] '{direction}' manager created "
                        f"(port={sensor_cfg.get('port', 'N/A')})")

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start all three sensor managers (opens ports, spins threads)."""
        for direction, mgr in self._managers.items():
            try:
                mgr.start()
                # Override the generic thread name with the direction-specific one
                if mgr._thread is not None:
                    mgr._thread.name = mgr._thread_name
                logger.info(f"[MultiRadarManager] '{direction}' started.")
            except Exception as e:
                logger.error(
                    f"[MultiRadarManager] Failed to start '{direction}': {e}. "
                    f"Other sensors continue."
                )

    def stop(self) -> None:
        """Stop all three sensor managers gracefully."""
        for direction, mgr in self._managers.items():
            try:
                mgr.stop()
                logger.info(f"[MultiRadarManager] '{direction}' stopped.")
            except Exception as e:
                logger.error(f"[MultiRadarManager] Error stopping '{direction}': {e}")

    # ── Data access ───────────────────────────────────────────────────────

    def getDistance(self, direction: str) -> Optional[UltrasonicReading]:
        """
        Return the latest filtered reading for the given direction.
        direction must be one of: 'front', 'left', 'right'
        Returns None if no reading yet or direction is unknown.
        """
        mgr = self._managers.get(direction)
        if mgr is None:
            logger.warning(f"[MultiRadarManager] Unknown direction: '{direction}'")
            return None
        return mgr.getDistance()

    def getDistanceAll(self) -> dict[str, Optional[UltrasonicReading]]:
        """
        Return readings from all three sensors at once.
        Returns: { "front": reading|None, "left": reading|None, "right": reading|None }
        """
        return {d: mgr.getDistance() for d, mgr in self._managers.items()}

    def is_obstacle_present(self, direction: str) -> bool:
        """Check obstacle threshold for one specific direction."""
        mgr = self._managers.get(direction)
        if mgr is None:
            return False
        reading = mgr.getDistance()
        if reading is None:
            return False
        return mgr.is_obstacle_present(reading)

    def obstacles_present(self) -> dict[str, bool]:
        """
        Check all three directions at once.
        Returns: { "front": bool, "left": bool, "right": bool }
        Useful for AutonomousController.avoidObstacle() to decide evasion direction.
        """
        result = {}
        for direction, mgr in self._managers.items():
            reading = mgr.getDistance()
            result[direction] = (
                mgr.is_obstacle_present(reading)
                if reading is not None else False
            )
        return result

    # ── Callbacks ─────────────────────────────────────────────────────────

    def register_callback(
            self,
            direction: str,
            fn: Callable[[UltrasonicReading], None],
    ) -> None:
        """
        Register a callback for one specific sensor direction.
        fn(reading) is called from that sensor's background thread.
        """
        mgr = self._managers.get(direction)
        if mgr:
            mgr.register_reading_callback(fn)
        else:
            logger.warning(f"[MultiRadarManager] register_callback: unknown direction '{direction}'")

    def register_callback_all(
            self,
            fn: Callable[[str, UltrasonicReading], None],
    ) -> None:
        """
        Register a single callback that fires for ALL three sensors.
        fn(direction, reading) — direction is "front", "left", or "right".

        Used by radar_node.py to handle all three sensors in one place.
        """
        for direction, mgr in self._managers.items():
            # Capture direction in closure
            def make_cb(d: str):
                def cb(reading: UltrasonicReading):
                    fn(d, reading)

                return cb

            mgr.register_reading_callback(make_cb(direction))

    # ── Cone fusion support ───────────────────────────────────────────────

    def get_cone_distance_stamp(
            self, direction: str = "front"
    ) -> Optional[ConeDistanceStamp]:
        """
        Return a ConeDistanceStamp for YOLO fusion.
        Defaults to 'front' since the camera faces forward and
        cone detections correspond to the front radar's coverage zone.
        """
        mgr = self._managers.get(direction)
        if mgr is None:
            return None
        return mgr.get_cone_distance_stamp()