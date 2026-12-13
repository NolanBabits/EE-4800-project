import argparse
from asyncio.log import logger
import csv
import logging
import math
import msvcrt
import sqlite3
import sys
import time
from datetime import datetime
import cv2
from ultralytics import solutions
import threading
import queue

#get video frames on cpu
class ThreadedVideoReader:
    def __init__(self, source: str, queue_size: int = 4, frame_stride: int = 1):
        self.cap = cv2.VideoCapture(source)
        assert self.cap.isOpened(), f"Error reading video file or stream: {source}"

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_stride = max(1, frame_stride)
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        raw_frame_idx = 0
        try:
            while not self._stop_event.is_set():
                success, frame = self.cap.read()
                if not success:
                    break

                raw_frame_idx += 1

                if (raw_frame_idx - 1) % self.frame_stride != 0:
                    continue

                while not self._stop_event.is_set():
                    try:
                        self._queue.put((raw_frame_idx, frame), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        finally:
            while not self._stop_event.is_set():
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def read(self) -> tuple[bool, int, any]:
        if self._stop_event.is_set() and self._queue.empty():
            return False, -1, None

        item = self._queue.get()
        if item is None:
            return False, -1, None

        frame_num, frame = item
        return True, frame_num, frame

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)
        self.cap.release()


#logger configuration
def configure_logger(
    log_file: str = "vehicle_detections.log",
    console_events: bool = False,
) -> logging.Logger:
    logger = logging.getLogger("VehicleCounter")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    if console_events:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

    return logger


def check_console_quit() -> bool:
    """Non-blocking check for 'q' in the console."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    while msvcrt.kbhit():
        if msvcrt.getwch().lower() == "q":
            return True
    return False

#Traffic Database Management Class
class TrafficDatabase:
    #initalize
    def __init__(self, db_path: str = "traffic_history.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self):
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_source TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    frames_measured INTEGER DEFAULT 0,
                    avg_inference_ms REAL DEFAULT 0.0,
                    avg_e2e_ms REAL DEFAULT 0.0,
                    p95_e2e_ms REAL DEFAULT 0.0,
                    p99_e2e_ms REAL DEFAULT 0.0,
                    e2e_fps REAL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS vehicle_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    recorded_at TEXT NOT NULL,
                    video_offset_sec REAL NOT NULL,
                    frame_number INTEGER NOT NULL,
                    vehicle_class TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    lane TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions (session_id)
                );

                CREATE INDEX IF NOT EXISTS idx_events_recorded_at
                    ON vehicle_events (recorded_at);
                CREATE INDEX IF NOT EXISTS idx_events_class_lane
                    ON vehicle_events (vehicle_class, lane);
                """
            )
        self._migrate_schema()

    #migrate schema to add new columns if missing
    def _migrate_schema(self):
        existing_cols = {
            row["name"]
            for row in self.conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        new_cols = {
            "avg_inference_ms": "REAL DEFAULT 0.0",
            "avg_e2e_ms": "REAL DEFAULT 0.0",
            "p95_e2e_ms": "REAL DEFAULT 0.0",
            "p99_e2e_ms": "REAL DEFAULT 0.0",
            "e2e_fps": "REAL DEFAULT 0.0",
        }
        with self.conn:
            for col, col_def in new_cols.items():
                if col not in existing_cols:
                    self.conn.execute(
                        f"ALTER TABLE sessions ADD COLUMN {col} {col_def}"
                    )

    #start a new session
    def start_session(self, video_source: str) -> int:
        started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO sessions (video_source, started_at) VALUES (?, ?)",
                (str(video_source), started_at),
            )
            return cursor.lastrowid
        
    #log a vehicle event
    def log_vehicle_event(
        self,
        session_id: int,
        recorded_at: str,
        video_offset_sec: float,
        frame_number: int,
        vehicle_class: str,
        direction: str,
        lane: str,
    ):
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO vehicle_events (
                    session_id, recorded_at, video_offset_sec,
                    frame_number, vehicle_class, direction, lane
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    recorded_at,
                    round(video_offset_sec, 3),
                    frame_number,
                    vehicle_class,
                    direction,
                    lane,
                ),
            )

    #end the current session
    def end_session(
        self,
        session_id: int,
        frames_measured: int,
        avg_inference_ms: float,
        avg_e2e_ms: float,
        p95_e2e_ms: float,
        p99_e2e_ms: float,
        e2e_fps: float,
    ):
        ended_at = datetime.now().astimezone().isoformat(timespec="seconds")
        with self.conn:
            self.conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?,
                    frames_measured = ?,
                    avg_inference_ms = ?,
                    avg_e2e_ms = ?,
                    p95_e2e_ms = ?,
                    p99_e2e_ms = ?,
                    e2e_fps = ?
                WHERE session_id = ?
                """,
                (
                    ended_at,
                    frames_measured,
                    round(avg_inference_ms, 2),
                    round(avg_e2e_ms, 2),
                    round(p95_e2e_ms, 2),
                    round(p99_e2e_ms, 2),
                    round(e2e_fps, 2),
                    session_id,
                ),
            )

    def close(self):
        self.conn.close()

    #latency tracker
class LatencyTracker:
    #initialize
    def __init__(self, warmup_frames: int = 5):
        self.warmup_frames = warmup_frames
        self.capture_samples_ms: list[float] = []
        self.inference_samples_ms: list[float] = []
        self.persistence_samples_ms: list[float] = []
        self.display_samples_ms: list[float] = []
        self.e2e_samples_ms: list[float] = []
        self.wall_start: float | None = None
        self.wall_end: float | None = None
    
    #record a frame's latency
    def record_frame(
        self,
        frame_index: int,
        capture_sec: float,
        inference_sec: float,
        persistence_sec: float,
        display_sec: float,
        e2e_sec: float,
    ):
        if frame_index < self.warmup_frames:
            return

        now = time.perf_counter()
        if self.wall_start is None:
            self.wall_start = now - e2e_sec
        self.wall_end = now

        self.capture_samples_ms.append(capture_sec * 1000.0)
        self.inference_samples_ms.append(inference_sec * 1000.0)
        self.persistence_samples_ms.append(persistence_sec * 1000.0)
        self.display_samples_ms.append(display_sec * 1000.0)
        self.e2e_samples_ms.append(e2e_sec * 1000.0)

    #compute percentile
    @staticmethod
    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        idx = min(
            len(sorted_vals) - 1,
            max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1),
        )
        return sorted_vals[idx]
    
    def summary(self) -> dict[str, float]:
        n = len(self.e2e_samples_ms)
        if n == 0:
            return {
                "frames_measured": 0,
                "avg_capture_ms": 0.0,
                "avg_inference_ms": 0.0,
                "avg_persistence_ms": 0.0,
                "avg_display_ms": 0.0,
                "avg_e2e_ms": 0.0,
                "min_e2e_ms": 0.0,
                "p50_e2e_ms": 0.0,
                "p95_e2e_ms": 0.0,
                "p99_e2e_ms": 0.0,
                "max_e2e_ms": 0.0,
                "inference_fps": 0.0,
                "e2e_fps": 0.0,
                "wall_clock_sec": 0.0,
                "wall_clock_fps": 0.0,
            }

        sorted_e2e = sorted(self.e2e_samples_ms)
        avg_capture = sum(self.capture_samples_ms) / n
        avg_inference = sum(self.inference_samples_ms) / n
        avg_persistence = sum(self.persistence_samples_ms) / n
        avg_display = sum(self.display_samples_ms) / n
        avg_e2e = sum(self.e2e_samples_ms) / n

        wall_sec = (
            (self.wall_end - self.wall_start)
            if (self.wall_start is not None and self.wall_end is not None)
            else 0.0
        )

        return {
            "frames_measured": n,
            "avg_capture_ms": avg_capture,
            "avg_inference_ms": avg_inference,
            "avg_persistence_ms": avg_persistence,
            "avg_display_ms": avg_display,
            "avg_e2e_ms": avg_e2e,
            "min_e2e_ms": sorted_e2e[0],
            "p50_e2e_ms": self._percentile(sorted_e2e, 50),
            "p95_e2e_ms": self._percentile(sorted_e2e, 95),
            "p99_e2e_ms": self._percentile(sorted_e2e, 99),
            "max_e2e_ms": sorted_e2e[-1],
            "inference_fps": (1000.0 / avg_inference) if avg_inference > 0 else 0.0,
            "e2e_fps": (1000.0 / avg_e2e) if avg_e2e > 0 else 0.0,
            "wall_clock_sec": wall_sec,
            "wall_clock_fps": (n / wall_sec) if wall_sec > 0 else 0.0,
        }

    #print a latency report
    def print_report(self):
        s = self.summary()
        n = int(s["frames_measured"])
        print(f"\nPipeline Latency Breakdown (from frame {self.warmup_frames}, n={n} frames):")
        if n == 0:
            print("  No frames measured.")
            return

        avg_e2e = s["avg_e2e_ms"] or 1.0
        stages = [
            ("1. Frame Capture / Decode", s["avg_capture_ms"]),
            ("2. YOLO Inference & Tracking", s["avg_inference_ms"]),
            ("3. Event Delta, Log & SQLite", s["avg_persistence_ms"]),
            ("4. Display / UI Event Loop", s["avg_display_ms"]),
        ]
        for label, ms in stages:
            share = (ms / avg_e2e) * 100.0
            print(f"  - {label:<30}: {ms:7.2f} ms ({share:5.1f}%)")

        print("-" * 58)
        print(
            f"  End-to-End Mean Latency        : {s['avg_e2e_ms']:7.2f} ms "
            f"({s['e2e_fps']:.2f} E2E FPS)"
        )
        print(
            f"  Inference-Only Throughput      : {s['avg_inference_ms']:7.2f} ms "
            f"({s['inference_fps']:.2f} Inference FPS)"
        )
        print(
            f"  E2E Percentiles (ms)           : "
            f"min={s['min_e2e_ms']:.2f} | p50={s['p50_e2e_ms']:.2f} | "
            f"p95={s['p95_e2e_ms']:.2f} | p99={s['p99_e2e_ms']:.2f} | "
            f"max={s['max_e2e_ms']:.2f}"
        )
        print(
            f"  Total Measured Wall Time       : {s['wall_clock_sec']:.2f} s "
            f"({s['wall_clock_fps']:.2f} sustained FPS)"
        )


    #traffic analytics from database
class TrafficAnalytics:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def print_historical_report(self):
        total_row = self.conn.execute(
            "SELECT COUNT(*) AS total FROM vehicle_events"
        ).fetchone()
        total_vehicles = total_row["total"] if total_row else 0

        print("\n" + "=" * 68)
        print("HISTORICAL TRAFFIC ANALYTICS REPORT")
        print("=" * 68)
        print(f"Total Logged Vehicles (All Sessions): {total_vehicles}")

        if total_vehicles == 0:
            print("No historical vehicle records found yet.")
            return

        print("\n--- Breakdown by Class & Lane ---")
        rows = self.conn.execute(
            """
            SELECT
                vehicle_class,
                SUM(CASE WHEN direction = 'IN' THEN 1 ELSE 0 END) AS right_lane,
                SUM(CASE WHEN direction = 'OUT' THEN 1 ELSE 0 END) AS left_lane,
                COUNT(*) AS total
            FROM vehicle_events
            GROUP BY vehicle_class
            ORDER BY total DESC
            """
        ).fetchall()
        for r in rows:
            print(
                f"  - {r['vehicle_class']:<12} | "
                f"Right Lane (IN): {r['right_lane']:<5} | "
                f"Left Lane (OUT): {r['left_lane']:<5} | "
                f"Total: {r['total']}"
            )

        print("\n--- Daily Traffic Volume ---")
        daily_rows = self.conn.execute(
            """
            SELECT
                SUBSTR(recorded_at, 1, 10) AS traffic_date,
                COUNT(*) AS count
            FROM vehicle_events
            GROUP BY traffic_date
            ORDER BY traffic_date DESC
            LIMIT 14
            """
        ).fetchall()
        for r in daily_rows:
            print(f"  - {r['traffic_date']}: {r['count']} vehicles")

        print("\n--- Hourly Traffic Distribution (Wall-Clock Hour) ---")
        hourly_rows = self.conn.execute(
            """
            SELECT
                SUBSTR(recorded_at, 12, 2) AS hour_of_day,
                COUNT(*) AS count
            FROM vehicle_events
            GROUP BY hour_of_day
            ORDER BY hour_of_day ASC
            """
        ).fetchall()
        peak_hour = max(hourly_rows, key=lambda x: x["count"])
        for r in hourly_rows:
            bar = "#" * min(r["count"], 40)
            print(f"  - {r['hour_of_day']}:00 | {r['count']:<5} {bar}")

        print(
            f"\nPeak Traffic Window: {peak_hour['hour_of_day']}:00 "
            f"({peak_hour['count']} vehicles)"
        )

        print("\n--- Recent Sessions (End-to-End Latency) ---")
        session_rows = self.conn.execute(
            """
            SELECT
                s.session_id,
                s.started_at,
                s.video_source,
                s.avg_e2e_ms,
                s.p95_e2e_ms,
                s.e2e_fps,
                COUNT(e.event_id) AS vehicles_counted
            FROM sessions s
            LEFT JOIN vehicle_events e ON s.session_id = e.session_id
            GROUP BY s.session_id
            ORDER BY s.session_id DESC
            LIMIT 5
            """
        ).fetchall()
        for s in session_rows:
            print(
                f"  - Session #{s['session_id']} [{s['started_at']}] "
                f"Vehicles={s['vehicles_counted']} | "
                f"E2E Avg={s['avg_e2e_ms']:.2f}ms (p95={s['p95_e2e_ms']:.2f}ms) | "
                f"E2E FPS={s['e2e_fps']:.2f}"
            )
        print("=" * 68 + "\n")

    def export_csv(self, output_csv: str = "traffic_events_export.csv"):
        rows = self.conn.execute(
            """
            SELECT
                e.event_id, e.session_id, s.video_source,
                e.recorded_at, e.video_offset_sec, e.frame_number,
                e.vehicle_class, e.direction, e.lane
            FROM vehicle_events e
            JOIN sessions s ON e.session_id = s.session_id
            ORDER BY e.event_id ASC
            """
        ).fetchall()

        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "event_id",
                    "session_id",
                    "video_source",
                    "recorded_at",
                    "video_offset_sec",
                    "frame_number",
                    "vehicle_class",
                    "direction",
                    "lane",
                ]
            )
            for r in rows:
                writer.writerow(list(r))
        print(f"Exported {len(rows)} historical records to '{output_csv}'.")

    #the counter
def run_counter(
    source: str,
    model_path: str,
    db: TrafficDatabase,
    show: bool = False,
    stride: int = 1,
    console_events: bool = False,
):
    logger = configure_logger(console_events=console_events)
    reader = ThreadedVideoReader(source, queue_size=4, frame_stride=stride)
    cap = cv2.VideoCapture(source)
    assert cap.isOpened(), f"Error reading video file or stream: {source}"

    fps = reader.fps
    region_points = [(20, 600), (1260, 600), (1260, 360), (20, 360)]

    counter = solutions.ObjectCounter(
        show=show,
        region=region_points,
        model=model_path,
        classes=[0, 1],
        line_width=2,
        device=0,
    )

    #setup
    session_id = db.start_session(source)
    start_msg = (
        f"Started Session #{session_id} | Source: {source} | Stride: {stride} | "
        "Press 'q' in console to quit."
    )
    print(start_msg)
    logger.info(start_msg)

    START_COUNT_FRAME = 5
    latency_tracker = LatencyTracker(warmup_frames=START_COUNT_FRAME)
    current_frame = 0
    last_results = None

    previous_counts: dict[tuple[str, str], int] = {}
    lane_map = {"IN": "Right Lane", "OUT": "Left Lane"}

    
    try:
        #while there is another frame
        while True:
            t_e2e_start = time.perf_counter()

            t_cap_start = t_e2e_start
            success, im0 = cap.read()
            t_cap_end = time.perf_counter()

            if not success:
                logger.info("Video processing completed or stream ended.")
                break

            #timer start
            current_frame += 1
            t_inf_start = time.perf_counter()
            results = counter(im0)
            last_results = results
            t_inf_end = time.perf_counter()

            t_persist_start = time.perf_counter()
            current_classwise = getattr(
                last_results,
                "classwise_count",
                getattr(counter, "classwise_count", {}),
            )

            now_iso = datetime.now().astimezone().isoformat(timespec="milliseconds")
            video_offset_sec = current_frame / fps

            #log events
            for cls_name, counts in current_classwise.items():
                if not isinstance(counts, dict):
                    continue
                for direction in ("IN", "OUT"):
                    new_total = counts.get(direction, 0)
                    prev_total = previous_counts.get((cls_name, direction), 0)
                    delta = new_total - prev_total

                    if delta > 0:
                        lane_name = lane_map[direction]
                        for _ in range(delta):
                            db.log_vehicle_event(
                                session_id=session_id,
                                recorded_at=now_iso,
                                video_offset_sec=video_offset_sec,
                                frame_number=current_frame,
                                vehicle_class=cls_name,
                                direction=direction,
                                lane=lane_name,
                            )
                            logger.info(
                                f"[Session #{session_id}] Frame {current_frame} "
                                f"(+{video_offset_sec:.2f}s) | {cls_name} -> "
                                f"{lane_name} ({direction})"
                            )
                        previous_counts[(cls_name, direction)] = new_total
            t_persist_end = time.perf_counter()

            #display and key handling
            t_disp_start = time.perf_counter()
            t_disp_end = time.perf_counter()

            #End-to-End Frame Timer End
            t_e2e_end = t_disp_end

            latency_tracker.record_frame(
                frame_index=current_frame,
                capture_sec=t_cap_end - t_cap_start,
                inference_sec=t_inf_end - t_inf_start,
                persistence_sec=t_persist_end - t_persist_start,
                display_sec=t_disp_end - t_disp_start,
                e2e_sec=t_e2e_end - t_e2e_start,
            )
            
            #q to quit  
            quit_requested = False
            if sys.stdin and sys.stdin.isatty():
                while msvcrt.kbhit():
                    if msvcrt.getwch().lower() == "q":
                        quit_requested = True
                        break

            if quit_requested:
                logger.info("User interrupted processing ('q' pressed).")
                break

    #cleanup and finalize
    finally:
        cap.release()
        cv2.destroyAllWindows()

        stats = latency_tracker.summary()
        db.end_session(
            session_id=session_id,
            frames_measured=int(stats["frames_measured"]),
            avg_inference_ms=stats["avg_inference_ms"],
            avg_e2e_ms=stats["avg_e2e_ms"],
            p95_e2e_ms=stats["p95_e2e_ms"],
            p99_e2e_ms=stats["p99_e2e_ms"],
            e2e_fps=stats["e2e_fps"],
        )

        print(f"\nSession #{session_id} Summary:")
        latency_tracker.print_report()

        print("\nVehicle Counts:")
        final_counts = getattr(
            last_results, "classwise_count", getattr(counter, "classwise_count", {})
        )
        for cls_name, counts in final_counts.items():
            if isinstance(counts, dict):
                cls_in = counts.get("IN", 0)
                cls_out = counts.get("OUT", 0)
                print(f"  - {cls_name}: Right Lane={cls_in}, Left Lane={cls_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vehicle Counter with Historical Analytics")
    parser.add_argument("--source", default="data/mine/vid/5.MP4", help="Video path or stream URL")
    parser.add_argument("--model", default="runs/detect/train-9/weights/best.engine", help="YOLO weights path")
    parser.add_argument("--db", default="traffic_history.db", help="SQLite database path")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame (e.g., 2 = 2x skip)")
    parser.add_argument("--console-events", action="store_true", help="Also print every crossing to console")
    parser.add_argument("--no-show", default=True, action="store_true", help="Disable OpenCV display window")
    parser.add_argument("--analytics-only", action="store_true", help="Print historical report without running video")
    parser.add_argument("--export-csv", default="", help="Optional CSV path to export all historical events")
    args = parser.parse_args()

    database = TrafficDatabase(args.db)
    try:
        if not args.analytics_only:
            run_counter(
                source=args.source,
                model_path=args.model,
                db=database,
                show=not args.no_show,
                stride=args.stride,
                console_events=args.console_events,
            )

        analytics = TrafficAnalytics(database.conn)
        analytics.print_historical_report()

        if args.export_csv:
            analytics.export_csv(args.export_csv)
    finally:
        database.close()