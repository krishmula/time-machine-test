"""
Incident Time Machine — Sliding Window Anomaly Detection (Temporal State Reconstruction Layer)
==============================================================================================

This script implements the layer that sits between raw Datadog metrics and the
Neo4j causal graph. It takes a continuous stream of metric data points, aggregates
them into sliding time windows, maintains a rolling baseline, and flags anomalies
using statistical methods — NO LLM involved.

THE PIPELINE:
    Raw metric data points (simulating Datadog API output)
        → Time-bucketed aggregation (sliding windows)
            → Rolling baseline computation (mean + stddev over history)
                → Z-score anomaly detection (current window vs baseline)
                    → Anomaly shape classification (spike, climb, step change, drop)
                        → Event objects (ready to insert into Neo4j causal graph)

ANOMALY SHAPES DETECTED:
    1. SPIKE       — Sudden jump in a single window (e.g., latency goes 45ms → 2300ms)
    2. MONOTONIC   — Steady climb over N consecutive windows (e.g., memory leak)
    3. STEP_CHANGE — New steady-state after a shift (e.g., bad deploy raises error baseline)
    4. DROP        — Value drops to near-zero (e.g., service crash, throughput dies)

WHY SLIDING WINDOWS (not tumbling windows):
    Tumbling windows chop time into non-overlapping bins: [0-30s] [30-60s] [60-90s].
    If an anomaly straddles a bin boundary (latency spikes at second 28), it gets split
    across two bins and diluted — you might miss it entirely.

    Sliding windows overlap: [0-30s] [15-45s] [30-60s] [45-75s]. Every point in time
    is covered by multiple windows. An anomaly at second 28 appears in both [0-30s] and
    [15-45s], so it can't hide at a boundary. The trade-off is more computation, but for
    a 5-hour hackathon demo with pre-collected data, that's irrelevant.

USAGE:
    python sliding_window_anomaly_detector.py

    No external dependencies besides Python stdlib. Runs entirely in-memory with
    synthetic data that simulates realistic service metrics during an incident.
"""

import math
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import deque

# =============================================================================
# DATA STRUCTURES
# =============================================================================


@dataclass
class MetricPoint:
    """A single metric data point — what Datadog would give you from its API."""

    timestamp: datetime
    service: str
    metric_name: str  # e.g., "p99_latency_ms", "cpu_pct", "memory_mb", "error_rate_pct"
    value: float


@dataclass
class WindowAggregate:
    """
    The result of aggregating all data points in a single sliding window.
    Contains statistical summaries of the raw points within that window.
    """

    window_start: datetime
    window_end: datetime
    service: str
    metric_name: str
    mean: float
    std: float
    min_val: float
    max_val: float
    count: int  # how many raw points fell in this window
    values: list = field(
        default_factory=list
    )  # the raw values (kept for shape analysis)


@dataclass
class AnomalyEvent:
    """
    An anomaly detected by the sliding window engine. This is the output format
    that feeds directly into the Neo4j causal graph as an Event node.

    Maps 1:1 to the event format in incident_causal_graph.py.
    """

    id: str
    timestamp: str  # ISO format
    service: str
    severity: str  # critical, high, medium, low
    type: str  # spike, monotonic_climb, step_change, drop, threshold_breach
    description: str
    metrics: dict  # raw numbers for the event
    z_score: float  # how many standard deviations from baseline
    shape: str  # the anomaly shape that was detected
    window_start: str
    window_end: str


# =============================================================================
# SLIDING WINDOW ENGINE
# =============================================================================


class SlidingWindowEngine:
    """
    Processes a stream of MetricPoints into overlapping time windows, computes
    aggregates for each window, and maintains a rolling baseline for comparison.

    Parameters:
        window_size_seconds:  Width of each sliding window (default: 30s)
        slide_step_seconds:   How far to slide between consecutive windows (default: 15s)
                              Setting this < window_size creates overlap.
        baseline_windows:     How many past windows to use for the rolling baseline (default: 20)
                              This gives us ~5 minutes of history at 15s slide steps.
    """

    def __init__(
        self, window_size_seconds=30, slide_step_seconds=15, baseline_windows=20
    ):
        self.window_size = timedelta(seconds=window_size_seconds)
        self.slide_step = timedelta(seconds=slide_step_seconds)
        self.baseline_window_count = baseline_windows

        # Keyed by (service, metric_name) → deque of WindowAggregates
        # The deque holds the last N windows for baseline computation
        self.baselines: dict[tuple[str, str], deque[WindowAggregate]] = {}

    def aggregate_window(
        self,
        points: list[MetricPoint],
        window_start: datetime,
        window_end: datetime,
        service: str,
        metric_name: str,
    ) -> Optional[WindowAggregate]:
        """
        Given raw data points and a window boundary, compute the aggregate.
        Returns None if no points fall within the window (gap in data).
        """
        # Filter points that fall within this window
        window_points = [
            p
            for p in points
            if window_start <= p.timestamp < window_end
            and p.service == service
            and p.metric_name == metric_name
        ]

        if not window_points:
            return None

        values = [p.value for p in window_points]
        n = len(values)
        mean = sum(values) / n
        # Population std dev (we have all points in the window, not a sample)
        variance = sum((v - mean) ** 2 for v in values) / n if n > 1 else 0.0
        std = math.sqrt(variance)

        return WindowAggregate(
            window_start=window_start,
            window_end=window_end,
            service=service,
            metric_name=metric_name,
            mean=mean,
            std=std,
            min_val=min(values),
            max_val=max(values),
            count=n,
            values=values,
        )

    def compute_baseline(self, service: str, metric_name: str) -> tuple[float, float]:
        """
        Compute the rolling baseline (mean of means, pooled std dev) from
        the last N windows of historical data.

        Returns (baseline_mean, baseline_std).
        If insufficient history, returns (0.0, 0.0) — caller should skip detection.
        """
        key = (service, metric_name)
        history = self.baselines.get(key, deque())

        if len(history) < 3:
            # Not enough history to establish a meaningful baseline.
            # Need at least 3 windows to compute a standard deviation.
            return 0.0, 0.0

        means = [w.mean for w in history]
        baseline_mean = sum(means) / len(means)
        # Std dev of the window means — this captures how much the metric
        # normally fluctuates between windows.
        variance = sum((m - baseline_mean) ** 2 for m in means) / len(means)
        baseline_std = math.sqrt(variance)

        return baseline_mean, baseline_std

    def update_baseline(self, aggregate: WindowAggregate):
        """Push a new window aggregate into the rolling baseline history."""
        key = (aggregate.service, aggregate.metric_name)
        if key not in self.baselines:
            self.baselines[key] = deque(maxlen=self.baseline_window_count)
        self.baselines[key].append(aggregate)

    def compute_z_score(
        self, current_mean: float, baseline_mean: float, baseline_std: float
    ) -> float:
        """
        How many standard deviations is the current window's mean from the baseline?

        A z-score of 3.0 means the current value is 3 standard deviations above
        the historical average — that's very unusual (99.7th percentile if normal).
        """
        if baseline_std == 0:
            # If there's zero variance in the baseline, any deviation is infinite.
            # In practice, this means the metric was perfectly flat and just changed.
            if current_mean != baseline_mean:
                return float("inf")
            return 0.0

        return (current_mean - baseline_mean) / baseline_std

    def process_stream(
        self, points: list[MetricPoint], service: str, metric_name: str
    ) -> list[WindowAggregate]:
        """
        Process an entire stream of metric points into sliding window aggregates.

        In a real system, this would be called incrementally as new data arrives.
        For this trial run, we process the full stream at once.
        """
        if not points:
            return []

        # Determine the time range of the data
        timestamps = [
            p.timestamp
            for p in points
            if p.service == service and p.metric_name == metric_name
        ]
        if not timestamps:
            return []

        stream_start = min(timestamps)
        stream_end = max(timestamps)

        # Generate all window boundaries
        aggregates = []
        current_window_start = stream_start
        while current_window_start + self.window_size <= stream_end + self.slide_step:
            window_end = current_window_start + self.window_size
            agg = self.aggregate_window(
                points, current_window_start, window_end, service, metric_name
            )
            if agg is not None:
                aggregates.append(agg)
            current_window_start += self.slide_step

        return aggregates


# =============================================================================
# ANOMALY SHAPE DETECTOR
# =============================================================================


class AnomalyShapeDetector:
    """
    Classifies the SHAPE of an anomaly by looking at the pattern across
    recent windows. This distinguishes between a sudden spike (single window),
    a gradual climb (memory leak), a step change (bad deploy), and a drop
    (service crash).

    Each shape implies different root cause hypotheses, which is valuable
    context for the causal graph and the LLM counterfactual layer.
    """

    @staticmethod
    def detect_shape(
        recent_windows: list[WindowAggregate], current_z: float, metric_name: str
    ) -> str:
        """
        Given the last N window aggregates and the current z-score,
        determine what shape the anomaly takes.
        """
        if len(recent_windows) < 3:
            return "spike"  # Not enough history to determine shape

        recent_means = [w.mean for w in recent_windows[-6:]]  # Look at last 6 windows

        # --- DROP DETECTION ---
        # If the current value is near zero and previous values were much higher,
        # this is a crash/drop pattern.
        if len(recent_means) >= 2:
            prev_avg = sum(recent_means[:-1]) / len(recent_means[:-1])
            current = recent_means[-1]
            if prev_avg > 0 and current / max(prev_avg, 0.001) < 0.1:
                return "drop"

        # --- MONOTONIC CLIMB DETECTION ---
        # If each of the last N windows has a higher mean than the previous one,
        # this is a gradual increase (memory leak, queue buildup, etc.)
        if len(recent_means) >= 4:
            diffs = [
                recent_means[i + 1] - recent_means[i]
                for i in range(len(recent_means) - 1)
            ]
            # "Monotonic" means most diffs are positive. We allow 1 non-positive
            # diff out of the sequence to handle noise.
            positive_diffs = sum(1 for d in diffs if d > 0)
            if positive_diffs >= len(diffs) - 1 and len(diffs) >= 3:
                # Also check that the total climb is substantial
                total_climb = recent_means[-1] - recent_means[0]
                if total_climb > 0 and recent_means[0] > 0:
                    climb_pct = total_climb / recent_means[0]
                    if climb_pct > 0.3:  # >30% increase over the window sequence
                        return "monotonic_climb"

        # --- STEP CHANGE DETECTION ---
        # If the first half of recent windows has a different steady-state than
        # the second half (both halves are relatively stable, but at different levels),
        # this is a step change.
        if len(recent_means) >= 4:
            midpoint = len(recent_means) // 2
            first_half = recent_means[:midpoint]
            second_half = recent_means[midpoint:]

            first_mean = sum(first_half) / len(first_half)
            second_mean = sum(second_half) / len(second_half)

            # Check that each half is relatively stable (low internal variance)
            first_var = sum((v - first_mean) ** 2 for v in first_half) / len(first_half)
            second_var = sum((v - second_mean) ** 2 for v in second_half) / len(
                second_half
            )

            first_cv = math.sqrt(first_var) / max(abs(first_mean), 0.001)
            second_cv = math.sqrt(second_var) / max(abs(second_mean), 0.001)

            # Both halves stable (CV < 0.3) but at significantly different levels
            if first_cv < 0.3 and second_cv < 0.3:
                level_diff = abs(second_mean - first_mean) / max(abs(first_mean), 0.001)
                if level_diff > 0.5:  # >50% shift between halves
                    return "step_change"

        # --- DEFAULT: SPIKE ---
        # If none of the above patterns match, it's a sudden spike in a single
        # window (or small number of windows).
        return "spike"


# =============================================================================
# ANOMALY DETECTION ORCHESTRATOR
# =============================================================================


class AnomalyDetector:
    """
    The main orchestrator that ties together the sliding window engine,
    baseline computation, z-score detection, and shape classification.

    Parameters:
        z_threshold:    Z-score above which an anomaly is flagged (default: 3.0)
        drop_threshold: Z-score below which a drop is flagged (default: -2.5)
        severity_map:   Maps z-score ranges to severity levels
    """

    def __init__(
        self,
        z_threshold=3.0,
        drop_threshold=-2.5,
        window_size=30,
        slide_step=15,
        baseline_windows=20,
    ):
        self.engine = SlidingWindowEngine(window_size, slide_step, baseline_windows)
        self.shape_detector = AnomalyShapeDetector()
        self.z_threshold = z_threshold
        self.drop_threshold = drop_threshold
        self.event_counter = 0

        # Track recent windows per (service, metric) for shape detection
        self.recent_windows: dict[tuple[str, str], list[WindowAggregate]] = {}

    def severity_from_z(self, z: float) -> str:
        """Map z-score magnitude to a severity level."""
        abs_z = abs(z)
        if abs_z >= 5.0:
            return "critical"
        elif abs_z >= 4.0:
            return "high"
        elif abs_z >= 3.0:
            return "medium"
        else:
            return "low"

    def detect(
        self, all_points: list[MetricPoint], service: str, metric_name: str
    ) -> list[AnomalyEvent]:
        """
        Run the full detection pipeline for one (service, metric_name) pair.

        Returns a list of AnomalyEvent objects — each one is ready to be
        inserted into the Neo4j causal graph.
        """
        # Step 1: Compute all sliding window aggregates
        aggregates = self.engine.process_stream(all_points, service, metric_name)

        anomalies = []
        key = (service, metric_name)
        if key not in self.recent_windows:
            self.recent_windows[key] = []

        for agg in aggregates:
            # Step 2: Compute baseline from historical windows
            baseline_mean, baseline_std = self.engine.compute_baseline(
                service, metric_name
            )

            # Step 3: Compute z-score (how abnormal is this window?)
            if baseline_mean != 0.0 or baseline_std != 0.0:
                z = self.engine.compute_z_score(agg.mean, baseline_mean, baseline_std)

                # Step 4: Check if z-score exceeds threshold
                is_anomaly = z >= self.z_threshold or z <= self.drop_threshold

                if is_anomaly:
                    # Step 5: Classify the anomaly shape
                    shape = self.shape_detector.detect_shape(
                        self.recent_windows[key], z, metric_name
                    )

                    # Step 6: Build the event object
                    self.event_counter += 1
                    severity = self.severity_from_z(z)

                    event = AnomalyEvent(
                        id=f"auto-evt-{self.event_counter:03d}",
                        timestamp=agg.window_end.isoformat(),
                        service=service,
                        severity=severity,
                        type=shape,
                        description=self._build_description(
                            service,
                            metric_name,
                            agg,
                            baseline_mean,
                            baseline_std,
                            z,
                            shape,
                        ),
                        metrics={
                            "current_mean": round(agg.mean, 2),
                            "baseline_mean": round(baseline_mean, 2),
                            "baseline_std": round(baseline_std, 2),
                            "window_min": round(agg.min_val, 2),
                            "window_max": round(agg.max_val, 2),
                            "sample_count": agg.count,
                        },
                        z_score=round(z, 2),
                        shape=shape,
                        window_start=agg.window_start.isoformat(),
                        window_end=agg.window_end.isoformat(),
                    )
                    anomalies.append(event)

            # Step 7: Update baseline with current window (AFTER detection, so
            # we don't let the anomaly contaminate the baseline it's compared against)
            self.recent_windows[key].append(agg)
            self.engine.update_baseline(agg)

        return anomalies

    def _build_description(
        self,
        service: str,
        metric_name: str,
        agg: WindowAggregate,
        baseline_mean: float,
        baseline_std: float,
        z: float,
        shape: str,
    ) -> str:
        """Generate a human-readable description of the anomaly."""
        shape_labels = {
            "spike": "Sudden spike",
            "monotonic_climb": "Gradual increase (possible leak/buildup)",
            "step_change": "Step change to new baseline",
            "drop": "Drop to near-zero (possible crash)",
        }
        shape_label = shape_labels.get(shape, "Anomaly")
        direction = "above" if z > 0 else "below"
        return (
            f"{shape_label} in {metric_name} on {service}: "
            f"current={agg.mean:.1f} vs baseline={baseline_mean:.1f} "
            f"({abs(z):.1f}σ {direction} normal)"
        )


# =============================================================================
# SYNTHETIC DATA GENERATOR
# =============================================================================
# This simulates the kind of data you'd pull from Datadog's metrics API.
# In the real system, you'd replace this with actual Datadog API calls.

import random


def generate_incident_scenario() -> list[MetricPoint]:
    """
    Generate a realistic multi-service incident scenario with different
    anomaly shapes across different services and metrics.

    Timeline (10 minutes of data, 1 data point per second):
        T+0:00 - T+2:00  → Normal baseline (all services healthy)
        T+2:00 - T+3:00  → Memory starts climbing on orders-service (monotonic)
        T+3:00 - T+3:05  → Orders-service p99 latency spikes (spike)
        T+3:30            → API gateway error rate jumps to new level (step change)
        T+4:00            → Auth-service throughput drops to zero (drop/crash)
        T+4:00 - T+6:00  → Auth-service restarts, memory continues climbing on orders
        T+6:00 - T+10:00 → Gradual recovery, but with a permanently elevated error baseline
    """
    random.seed(42)  # Reproducible results
    points = []
    t0 = datetime(
        2026, 2, 14, 14, 30, 0
    )  # Same incident day as the causal graph script

    # Helper: generate a noisy value around a center with some jitter
    def noisy(center, noise_pct=0.05):
        noise = center * noise_pct * random.gauss(0, 1)
        return max(0, center + noise)

    for second in range(600):  # 10 minutes = 600 seconds
        t = t0 + timedelta(seconds=second)
        minute = second / 60.0

        # ──────────────────────────────────────────────────────────────
        # ORDERS-SERVICE: p99 latency
        # Normal ~45ms, spikes to ~2300ms at T+3:00, recovers slowly
        # ──────────────────────────────────────────────────────────────
        if minute < 3.0:
            lat = noisy(45, 0.08)
        elif minute < 3.5:
            # Sudden spike — this is the classic latency anomaly
            lat = noisy(2300, 0.15)
        elif minute < 5.0:
            # Slowly recovering
            progress = (minute - 3.5) / 1.5
            lat = noisy(2300 - (2300 - 120) * progress, 0.1)
        else:
            # Recovered but slightly elevated
            lat = noisy(80, 0.08)

        points.append(MetricPoint(t, "orders-service", "p99_latency_ms", lat))

        # ──────────────────────────────────────────────────────────────
        # ORDERS-SERVICE: memory usage (MB)
        # Normal ~512MB, starts leaking at T+2:00, climbs steadily
        # ──────────────────────────────────────────────────────────────
        if minute < 2.0:
            mem = noisy(512, 0.02)
        else:
            # Memory leak: gains ~50MB per minute after the leak starts
            leak_minutes = minute - 2.0
            mem = noisy(512 + leak_minutes * 50, 0.02)

        points.append(MetricPoint(t, "orders-service", "memory_mb", mem))

        # ──────────────────────────────────────────────────────────────
        # API-GATEWAY: error rate (%)
        # Normal ~0.5%, step change to ~12% at T+3:30
        # ──────────────────────────────────────────────────────────────
        if minute < 3.5:
            err = noisy(0.5, 0.2)
        elif minute < 7.0:
            # New steady-state — this is a step change, not a spike
            err = noisy(12.0, 0.1)
        else:
            # Eventually recovers
            err = noisy(2.0, 0.15)

        points.append(MetricPoint(t, "api-gateway", "error_rate_pct", err))

        # ──────────────────────────────────────────────────────────────
        # AUTH-SERVICE: throughput (requests/sec)
        # Normal ~500 rps, drops to near-zero at T+4:00 (crash), restarts at T+4:30
        # ──────────────────────────────────────────────────────────────
        if minute < 4.0:
            tput = noisy(500, 0.05)
        elif minute < 4.5:
            # Crashed — throughput drops to near-zero
            tput = noisy(2, 0.5)
        elif minute < 5.0:
            # Restarting — throughput ramps back up
            progress = (minute - 4.5) / 0.5
            tput = noisy(500 * progress, 0.1)
        else:
            tput = noisy(500, 0.05)

        points.append(MetricPoint(t, "auth-service", "throughput_rps", tput))

        # ──────────────────────────────────────────────────────────────
        # POSTGRES: active connections
        # Normal ~20, saturates at 50 around T+2:30, stays maxed out
        # ──────────────────────────────────────────────────────────────
        if minute < 2.0:
            conns = noisy(20, 0.1)
        elif minute < 2.5:
            # Climbing toward saturation
            progress = (minute - 2.0) / 0.5
            conns = noisy(20 + 30 * progress, 0.05)
        elif minute < 5.0:
            # Saturated at max
            conns = noisy(50, 0.02)
        else:
            # Pool drains as load decreases
            conns = noisy(30, 0.1)

        points.append(MetricPoint(t, "postgres-orders", "active_connections", conns))

    return points


# =============================================================================
# MAIN — Run the full pipeline and display results
# =============================================================================


def main():
    print("=" * 78)
    print("INCIDENT TIME MACHINE — Sliding Window Anomaly Detection Trial")
    print("=" * 78)

    # --- Generate synthetic data ---
    print("\n[1/4] Generating synthetic incident data...")
    points = generate_incident_scenario()
    print(f"  ✓ Generated {len(points)} data points across 5 metric streams")
    print(f"  ✓ Timeline: 10 minutes, 1 sample/second per metric")

    # --- List the services and metrics we'll analyze ---
    streams = [
        ("orders-service", "p99_latency_ms"),
        ("orders-service", "memory_mb"),
        ("api-gateway", "error_rate_pct"),
        ("auth-service", "throughput_rps"),
        ("postgres-orders", "active_connections"),
    ]

    # --- Run detection ---
    print("\n[2/4] Running sliding window anomaly detection...")
    print(f"  Window size: 30 seconds")
    print(f"  Slide step:  15 seconds (50% overlap)")
    print(f"  Baseline:    last 20 windows (~5 minutes of history)")
    print(f"  Z-threshold: ±3.0 standard deviations")

    detector = AnomalyDetector(
        z_threshold=3.0,
        drop_threshold=-2.5,
        window_size=30,
        slide_step=15,
        baseline_windows=20,
    )

    all_anomalies: list[AnomalyEvent] = []
    for service, metric in streams:
        anomalies = detector.detect(points, service, metric)
        all_anomalies.extend(anomalies)

    print(f"  ✓ Detected {len(all_anomalies)} anomaly events")

    # --- Display results grouped by service ---
    print("\n[3/4] Anomaly Detection Results:")
    print("─" * 78)

    # Group by service
    by_service: dict[str, list[AnomalyEvent]] = {}
    for a in all_anomalies:
        by_service.setdefault(a.service, []).append(a)

    for service in dict.fromkeys(s for s, _ in streams):  # preserve order
        events = by_service.get(service, [])
        if not events:
            print(f"\n  {service}: (no anomalies detected)")
            continue

        print(f"\n  {service}:")
        for evt in events:
            sev_icon = {
                "critical": "🔴",
                "high": "🟠",
                "medium": "🟡",
                "low": "⚪",
            }.get(evt.severity, "?")
            print(
                f"    {sev_icon} [{evt.severity.upper():<8}] {evt.id}  z={evt.z_score:>6.1f}  "
                f"shape={evt.shape:<16} {evt.metrics['current_mean']:>8.1f} vs baseline {evt.metrics['baseline_mean']:>8.1f}"
            )

    # --- Show shape detection summary ---
    print("\n" + "─" * 78)
    print("\n[4/4] Anomaly Shape Summary:")

    shape_counts = {}
    for a in all_anomalies:
        shape_counts[a.shape] = shape_counts.get(a.shape, 0) + 1

    shape_explanations = {
        "spike": "Sudden single-window deviation (e.g., latency spike)",
        "monotonic_climb": "Steady increase over consecutive windows (e.g., memory leak)",
        "step_change": "Shift to a new steady-state (e.g., bad deploy, config change)",
        "drop": "Value crashed to near-zero (e.g., service crash)",
    }
    for shape, count in sorted(shape_counts.items(), key=lambda x: -x[1]):
        explanation = shape_explanations.get(shape, "")
        print(f"  {shape:<20} × {count:<3}  — {explanation}")

    # --- Output as JSON (for piping into the causal graph script) ---
    print("\n" + "─" * 78)
    print("\nSample event (JSON format for Neo4j ingestion):")
    if all_anomalies:
        sample = all_anomalies[0]
        print(json.dumps(asdict(sample), indent=2))

    # --- Show the first detected anomaly per service for quick inspection ---
    print("\n" + "=" * 78)
    print("FIRST ANOMALY DETECTED PER SERVICE (earliest signal of trouble):")
    print("=" * 78)
    seen_services = set()
    for a in sorted(all_anomalies, key=lambda x: x.timestamp):
        if a.service not in seen_services:
            seen_services.add(a.service)
            print(f"\n  {a.service}:")
            print(f"    Time:     {a.timestamp}")
            print(f"    Type:     {a.shape}")
            print(f"    Z-score:  {a.z_score}")
            print(f"    Summary:  {a.description}")

    print("\n" + "=" * 78)
    print("✅ Trial complete!")
    print("   These AnomalyEvent objects map directly to the Event nodes")
    print("   in the Neo4j causal graph from incident_causal_graph.py.")
    print("   The pipeline: Datadog API → this script → causal graph → LLM layer")
    print("=" * 78)


if __name__ == "__main__":
    main()
