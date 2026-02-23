"""
Incident Time Machine — Full End-to-End Trial
==============================================

A single self-contained script that runs the ENTIRE Incident Time Machine pipeline:

    Synthetic Datadog metrics
        → Sliding window anomaly detection
            → Automatic causal link inference
                → Neo4j causal graph construction
                    → Analytical queries (root cause, blast radius, counterfactuals)

This is your pre-hackathon validation. If this script runs and produces a correct
causal graph, you know the architecture works and you just need to swap the synthetic
data generator with real Datadog API calls on hackathon day.

REQUIREMENTS:
    pip install neo4j
    docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \
        -e NEO4J_AUTH=neo4j/testpassword neo4j:latest

USAGE:
    python incident_time_machine_trial.py
    Then open http://localhost:7474 and run: MATCH (n)-[r]->(m) RETURN n, r, m
"""

import json
import math
import random
import sys
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Optional

# =============================================================================
# CONFIG
# =============================================================================

NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "testpassword"

# Incident timeline
INCIDENT_START = datetime(2026, 2, 14, 14, 30, 0)

# Sliding window parameters
WINDOW_SIZE_SECONDS = 30
SLIDE_STEP_SECONDS = 15
BASELINE_WINDOW_COUNT = 20
Z_THRESHOLD = 3.0
DROP_Z_THRESHOLD = -2.5

# Causal inference parameters
CAUSAL_MAX_LAG_SECONDS = 90  # Max time between cause and effect
MIN_ABSOLUTE_DEVIATION_PCT = (
    0.05  # 5% minimum deviation to avoid tight-baseline false alarms
)


# =============================================================================
# LAYER 0: DATA STRUCTURES
# =============================================================================


@dataclass
class MetricPoint:
    """A single raw metric sample — what Datadog's API returns."""

    timestamp: datetime
    service: str
    metric_name: str
    value: float


@dataclass
class WindowAggregate:
    """Statistical summary of one sliding window."""

    window_start: datetime
    window_end: datetime
    service: str
    metric_name: str
    mean: float
    std: float
    min_val: float
    max_val: float
    count: int
    values: list = field(default_factory=list)


@dataclass
class AnomalyEvent:
    """
    A detected anomaly — the output of Layer 1 and the input to Layer 2.
    This becomes an Event node in the Neo4j causal graph.
    """

    id: str
    timestamp: datetime  # window_end time (when the anomaly was observable)
    service: str
    metric_name: str
    severity: str
    anomaly_type: str  # spike, monotonic_climb, step_change, drop
    description: str
    z_score: float
    current_mean: float
    baseline_mean: float
    baseline_std: float
    window_start: datetime
    window_end: datetime


@dataclass
class CausalLink:
    """
    An inferred causal relationship between two anomaly events.
    This becomes a CAUSED relationship in Neo4j.
    """

    from_event_id: str
    to_event_id: str
    mechanism: str
    confidence: float
    lag_seconds: float
    reasoning: str  # human-readable explanation of WHY we think this is causal


# =============================================================================
# LAYER 0.5: SERVICE DEPENDENCY GRAPH
# =============================================================================
# This is the architectural knowledge your system needs — which services call
# which other services. In a real system you'd pull this from Datadog's service
# map or APM dependency graph. For the trial, we hardcode it.

SERVICE_DEPENDENCIES = {
    # "downstream": ["upstream1", "upstream2"]
    # Read as: "downstream depends on upstream" (upstream failure can cause downstream failure)
    "orders-service": ["postgres-orders"],
    "api-gateway": ["orders-service", "auth-service", "payments-service"],
    "payments-service": ["auth-service"],
    "inventory-service": ["postgres-orders", "orders-service"],
    "auth-service": [],  # Auth has no internal dependencies in this topology
    "postgres-orders": [],  # Database is a leaf dependency
}


# Reverse map: "if X breaks, who feels it?"
# This is used for causal inference — a failure in X can cause failures in anything
# that depends on X (directly or transitively).
def compute_downstream_map(deps: dict) -> dict:
    """
    Inverts the dependency graph.
    Returns: { service: [services that depend on it] }
    """
    downstream = {svc: [] for svc in deps}
    for dependent, upstreams in deps.items():
        for upstream in upstreams:
            if upstream in downstream:
                downstream[upstream].append(dependent)
    return downstream


DOWNSTREAM_MAP = compute_downstream_map(SERVICE_DEPENDENCIES)

SERVICE_METADATA = {
    "api-gateway": {"team": "platform", "tier": "T0"},
    "orders-service": {"team": "commerce", "tier": "T0"},
    "auth-service": {"team": "platform", "tier": "T0"},
    "payments-service": {"team": "payments", "tier": "T1"},
    "inventory-service": {"team": "commerce", "tier": "T1"},
    "postgres-orders": {"team": "data", "tier": "T0"},
}


# =============================================================================
# LAYER 1: SLIDING WINDOW ANOMALY DETECTION
# =============================================================================


class SlidingWindowEngine:
    """Processes raw metric streams into overlapping time-windowed aggregates."""

    def __init__(self, window_size_sec=30, slide_step_sec=15, baseline_count=20):
        self.window_size = timedelta(seconds=window_size_sec)
        self.slide_step = timedelta(seconds=slide_step_sec)
        self.baseline_count = baseline_count
        self.baselines: dict[tuple[str, str], deque[WindowAggregate]] = {}

    def aggregate_window(
        self,
        points: list[MetricPoint],
        window_start: datetime,
        window_end: datetime,
        service: str,
        metric: str,
    ) -> Optional[WindowAggregate]:
        values = [
            p.value
            for p in points
            if window_start <= p.timestamp < window_end
            and p.service == service
            and p.metric_name == metric
        ]
        if not values:
            return None

        n = len(values)
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / n if n > 1 else 0.0

        return WindowAggregate(
            window_start=window_start,
            window_end=window_end,
            service=service,
            metric_name=metric,
            mean=mean,
            std=math.sqrt(variance),
            min_val=min(values),
            max_val=max(values),
            count=n,
            values=values,
        )

    def get_baseline(self, service: str, metric: str) -> tuple[float, float]:
        history = self.baselines.get((service, metric), deque())
        if len(history) < 3:
            return 0.0, 0.0
        means = [w.mean for w in history]
        bl_mean = sum(means) / len(means)
        variance = sum((m - bl_mean) ** 2 for m in means) / len(means)
        return bl_mean, math.sqrt(variance)

    def update_baseline(self, agg: WindowAggregate):
        key = (agg.service, agg.metric_name)
        if key not in self.baselines:
            self.baselines[key] = deque(maxlen=self.baseline_count)
        self.baselines[key].append(agg)

    def process_stream(
        self, points: list[MetricPoint], service: str, metric: str
    ) -> list[WindowAggregate]:
        timestamps = [
            p.timestamp
            for p in points
            if p.service == service and p.metric_name == metric
        ]
        if not timestamps:
            return []

        start, end = min(timestamps), max(timestamps)
        aggregates = []
        ws = start
        while ws + self.window_size <= end + self.slide_step:
            agg = self.aggregate_window(
                points, ws, ws + self.window_size, service, metric
            )
            if agg:
                aggregates.append(agg)
            ws += self.slide_step
        return aggregates


class AnomalyShapeDetector:
    """Classifies anomaly shape from the pattern across recent windows."""

    @staticmethod
    def detect(recent_windows: list[WindowAggregate], z: float) -> str:
        if len(recent_windows) < 3:
            return "spike"

        recent_means = [w.mean for w in recent_windows[-8:]]

        # DROP: current value is <10% of recent average
        if len(recent_means) >= 2:
            prev_avg = sum(recent_means[:-1]) / len(recent_means[:-1])
            if prev_avg > 0 and recent_means[-1] / max(prev_avg, 0.001) < 0.1:
                return "drop"

        # MONOTONIC CLIMB: most consecutive diffs are positive, total climb > 30%
        if len(recent_means) >= 4:
            diffs = [
                recent_means[i + 1] - recent_means[i]
                for i in range(len(recent_means) - 1)
            ]
            positive = sum(1 for d in diffs if d > 0)
            if positive >= len(diffs) - 1 and len(diffs) >= 3:
                total_climb = recent_means[-1] - recent_means[0]
                if recent_means[0] > 0 and total_climb / recent_means[0] > 0.3:
                    return "monotonic_climb"

        # STEP CHANGE: two stable halves at different levels
        if len(recent_means) >= 6:
            mid = len(recent_means) // 2
            first_half, second_half = recent_means[:mid], recent_means[mid:]
            fm, sm = sum(first_half) / len(first_half), sum(second_half) / len(
                second_half
            )
            fv = sum((v - fm) ** 2 for v in first_half) / len(first_half)
            sv = sum((v - sm) ** 2 for v in second_half) / len(second_half)
            f_cv = math.sqrt(fv) / max(abs(fm), 0.001)
            s_cv = math.sqrt(sv) / max(abs(sm), 0.001)
            if f_cv < 0.3 and s_cv < 0.3:
                if abs(sm - fm) / max(abs(fm), 0.001) > 0.5:
                    return "step_change"

        return "spike"


class AnomalyDetector:
    """
    The full Layer 1 pipeline: sliding windows → baseline → z-score → shape.
    Outputs AnomalyEvent objects ready for causal inference (Layer 2).
    """

    def __init__(self):
        self.engine = SlidingWindowEngine(
            WINDOW_SIZE_SECONDS, SLIDE_STEP_SECONDS, BASELINE_WINDOW_COUNT
        )
        self.shape_detector = AnomalyShapeDetector()
        self.event_counter = 0
        self.recent: dict[tuple[str, str], list[WindowAggregate]] = {}

    def _severity(self, z: float) -> str:
        az = abs(z)
        if az >= 5.0:
            return "critical"
        if az >= 4.0:
            return "high"
        if az >= 3.0:
            return "medium"
        return "low"

    def detect_all(
        self, points: list[MetricPoint], streams: list[tuple[str, str]]
    ) -> list[AnomalyEvent]:
        """Run detection across all (service, metric) pairs."""
        all_events = []
        for service, metric in streams:
            events = self._detect_one(points, service, metric)
            all_events.extend(events)
        # Sort by timestamp so causal inference sees them in order
        all_events.sort(key=lambda e: e.timestamp)
        return all_events

    def _detect_one(
        self, points: list[MetricPoint], service: str, metric: str
    ) -> list[AnomalyEvent]:
        aggregates = self.engine.process_stream(points, service, metric)
        events = []
        key = (service, metric)
        if key not in self.recent:
            self.recent[key] = []

        for agg in aggregates:
            bl_mean, bl_std = self.engine.get_baseline(service, metric)

            if bl_mean != 0.0 or bl_std != 0.0:
                # Z-score computation
                if bl_std == 0:
                    z = float("inf") if agg.mean != bl_mean else 0.0
                else:
                    z = (agg.mean - bl_mean) / bl_std

                is_anomaly = z >= Z_THRESHOLD or z <= DROP_Z_THRESHOLD

                # ── FIX for tight-baseline false alarms ──
                # Also require the absolute deviation to be at least 5% of baseline.
                # This prevents flagging a metric that went from 500.0 to 496.5 as
                # "critical" just because the baseline had near-zero variance.
                if bl_mean != 0:
                    abs_deviation_pct = abs(agg.mean - bl_mean) / abs(bl_mean)
                    if abs_deviation_pct < MIN_ABSOLUTE_DEVIATION_PCT:
                        is_anomaly = False

                if is_anomaly:
                    shape = self.shape_detector.detect(self.recent[key], z)
                    self.event_counter += 1
                    direction = "above" if z > 0 else "below"

                    shape_labels = {
                        "spike": "Sudden spike",
                        "monotonic_climb": "Gradual increase",
                        "step_change": "Step change to new baseline",
                        "drop": "Drop to near-zero",
                    }

                    events.append(
                        AnomalyEvent(
                            id=f"evt-{self.event_counter:03d}",
                            timestamp=agg.window_end,
                            service=service,
                            metric_name=metric,
                            severity=self._severity(z),
                            anomaly_type=shape,
                            description=(
                                f"{shape_labels.get(shape, 'Anomaly')} in {metric} on {service}: "
                                f"{agg.mean:.1f} vs baseline {bl_mean:.1f} "
                                f"({abs(z):.1f}σ {direction} normal)"
                            ),
                            z_score=round(z, 2),
                            current_mean=round(agg.mean, 2),
                            baseline_mean=round(bl_mean, 2),
                            baseline_std=round(bl_std, 2),
                            window_start=agg.window_start,
                            window_end=agg.window_end,
                        )
                    )

            self.recent[key].append(agg)
            self.engine.update_baseline(agg)

        return events


# =============================================================================
# LAYER 2: CAUSAL LINK INFERENCE
# =============================================================================
# This is the layer that takes a flat list of anomaly events and figures out
# which ones CAUSED which others. It uses two signals:
#
#   1. TEMPORAL ORDERING: cause must precede effect
#   2. SERVICE DEPENDENCY: the service where the cause occurred must be upstream
#      of the service where the effect occurred (directly or transitively)
#
# This is deterministic graph analysis — no LLM needed.


class CausalInferenceEngine:
    """
    Infers causal links between detected anomaly events using the service
    dependency graph and temporal ordering.
    """

    def __init__(self, dependencies: dict, downstream_map: dict):
        self.deps = dependencies
        self.downstream = downstream_map
        # Precompute transitive downstream closure for each service.
        # "If postgres-orders fails, what can eventually be affected?"
        self._transitive_downstream = {}
        for svc in dependencies:
            self._transitive_downstream[svc] = self._compute_transitive(svc)

    def _compute_transitive(self, service: str, visited: set = None) -> set:
        """BFS/DFS to find all services transitively downstream of `service`."""
        if visited is None:
            visited = set()
        for ds in self.downstream.get(service, []):
            if ds not in visited:
                visited.add(ds)
                self._compute_transitive(ds, visited)
        return visited

    def can_cause(self, upstream_service: str, downstream_service: str) -> bool:
        """Can a failure in upstream_service cause a failure in downstream_service?"""
        if upstream_service == downstream_service:
            return True  # Same service, different metrics (e.g., memory leak → latency)
        return downstream_service in self._transitive_downstream.get(
            upstream_service, set()
        )

    def infer_links(self, events: list[AnomalyEvent]) -> list[CausalLink]:
        """
        For each pair of events (A, B) where A precedes B:
          - Check if A's service can cause B's service (dependency graph)
          - Check if the time lag is within bounds
          - Score the confidence based on lag tightness and dependency directness

        We also deduplicate: if event B already has a direct upstream cause,
        we don't add a weaker transitive link for the same dependency path.
        """
        links = []
        # Track which events already have an inferred cause, so we prefer
        # the strongest (earliest, most direct) cause for each effect.
        best_cause_for: dict[str, CausalLink] = {}

        for i, cause in enumerate(events):
            for j, effect in enumerate(events):
                if i >= j:
                    continue  # cause must come before effect in sorted order

                # Temporal check
                lag = (effect.timestamp - cause.timestamp).total_seconds()
                if lag < 0 or lag > CAUSAL_MAX_LAG_SECONDS:
                    continue

                # Dependency check
                if not self.can_cause(cause.service, effect.service):
                    continue

                # Score confidence based on:
                #   - Temporal proximity (closer in time → higher confidence)
                #   - Dependency directness (direct dep → higher than transitive)
                #   - Z-score magnitude of the cause (stronger signal → more likely root cause)
                temporal_score = max(0, 1.0 - (lag / CAUSAL_MAX_LAG_SECONDS))

                is_direct = (
                    cause.service in self.deps.get(effect.service, [])
                    or cause.service == effect.service
                )
                directness_score = 0.9 if is_direct else 0.6

                z_magnitude_score = min(1.0, abs(cause.z_score) / 10.0)

                confidence = round(
                    0.4 * temporal_score
                    + 0.35 * directness_score
                    + 0.25 * z_magnitude_score,
                    3,
                )

                # Determine the causal mechanism
                mechanism = self._infer_mechanism(cause, effect)

                link = CausalLink(
                    from_event_id=cause.id,
                    to_event_id=effect.id,
                    mechanism=mechanism,
                    confidence=confidence,
                    lag_seconds=round(lag, 1),
                    reasoning=(
                        f"{cause.service}({cause.metric_name}) → {effect.service}({effect.metric_name}): "
                        f"lag={lag:.0f}s, {'direct' if is_direct else 'transitive'} dependency"
                    ),
                )

                # Keep only the best (highest confidence) cause for each effect.
                # This prevents an event from having 5 incoming causal edges when
                # really only the most direct one matters.
                existing = best_cause_for.get(effect.id)
                if existing is None or link.confidence > existing.confidence:
                    best_cause_for[effect.id] = link

        # However, we also want to capture cases where an effect genuinely has
        # multiple independent causes (convergent causation). So we keep a link
        # if it comes from a DIFFERENT service than the current best cause.
        all_candidates = []
        for i, cause in enumerate(events):
            for j, effect in enumerate(events):
                if i >= j:
                    continue
                lag = (effect.timestamp - cause.timestamp).total_seconds()
                if lag < 0 or lag > CAUSAL_MAX_LAG_SECONDS:
                    continue
                if not self.can_cause(cause.service, effect.service):
                    continue

                temporal_score = max(0, 1.0 - (lag / CAUSAL_MAX_LAG_SECONDS))
                is_direct = (
                    cause.service in self.deps.get(effect.service, [])
                    or cause.service == effect.service
                )
                directness_score = 0.9 if is_direct else 0.6
                z_magnitude_score = min(1.0, abs(cause.z_score) / 10.0)
                confidence = round(
                    0.4 * temporal_score
                    + 0.35 * directness_score
                    + 0.25 * z_magnitude_score,
                    3,
                )
                mechanism = self._infer_mechanism(cause, effect)

                all_candidates.append(
                    CausalLink(
                        from_event_id=cause.id,
                        to_event_id=effect.id,
                        mechanism=mechanism,
                        confidence=confidence,
                        lag_seconds=round(lag, 1),
                        reasoning=(
                            f"{cause.service}({cause.metric_name}) → {effect.service}({effect.metric_name}): "
                            f"lag={lag:.0f}s, {'direct' if is_direct else 'transitive'} dependency"
                        ),
                    )
                )

        # Deduplicate: for each effect, keep the best cause per unique source service.
        # This allows convergent causes (two different services both causing the same
        # downstream failure) while preventing redundant links from the same source.
        final_links = {}
        for link in sorted(all_candidates, key=lambda l: -l.confidence):
            dedup_key = (link.to_event_id, link.from_event_id)
            source_key = (
                link.to_event_id,
                next((e.service for e in events if e.id == link.from_event_id), None),
            )
            if dedup_key not in final_links:
                # Check: don't add a transitive link if a direct link from the
                # same source service already exists for this effect
                existing_sources = {
                    next((e.service for e in events if e.id == fl.from_event_id), None)
                    for key, fl in final_links.items()
                    if key[0] == link.to_event_id
                }
                cause_svc = next(
                    (e.service for e in events if e.id == link.from_event_id), None
                )

                if cause_svc not in existing_sources:
                    final_links[dedup_key] = link

        return list(final_links.values())

    def _infer_mechanism(self, cause: AnomalyEvent, effect: AnomalyEvent) -> str:
        """
        Infer the causal mechanism based on the metric types involved.
        This is pattern-matching on known failure modes — not LLM reasoning.
        """
        c_metric = cause.metric_name
        e_metric = effect.metric_name

        # Same service, different metrics
        if cause.service == effect.service:
            if "memory" in c_metric and "latency" in e_metric:
                return "memory_pressure_latency"
            if "connection" in c_metric and "latency" in e_metric:
                return "connection_starvation"
            if "cpu" in c_metric and "latency" in e_metric:
                return "cpu_saturation"
            return "internal_resource_contention"

        # Cross-service
        if "latency" in c_metric and "error" in e_metric:
            return "upstream_timeout"
        if "throughput" in c_metric and cause.z_score < 0:
            return "dependency_unavailable"
        if "connection" in c_metric and "latency" in e_metric:
            return "connection_pool_starvation"
        if "error" in c_metric and "error" in e_metric:
            return "error_propagation"
        if "memory" in c_metric:
            return "upstream_resource_exhaustion"

        return "dependency_degradation"


# =============================================================================
# LAYER 3: NEO4J GRAPH CONSTRUCTION
# =============================================================================


def build_neo4j_graph(events: list[AnomalyEvent], links: list[CausalLink]):
    """
    Takes the output of Layers 1+2 and constructs the causal graph in Neo4j.
    """
    from neo4j import GraphDatabase

    print("\n[3/5] Connecting to Neo4j...")
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        print("  ✓ Connected")
    except Exception as e:
        print(f"\n  ✗ Connection failed: {e}")
        print(f"\n  Start Neo4j with:")
        print(f"    docker run -d --name neo4j -p 7474:7474 -p 7687:7687 \\")
        print(f"      -e NEO4J_AUTH=neo4j/testpassword neo4j:latest")
        print(f"\n  Wait ~15 seconds for it to boot, then re-run this script.")
        sys.exit(1)

    print("\n[4/5] Building causal graph in Neo4j...")
    with driver.session() as session:
        # Clear existing data
        session.run("MATCH (n) DETACH DELETE n")
        print("  ✓ Cleared existing data")

        # Constraints
        for c in [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Event) REQUIRE e.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Service) REQUIRE s.name IS UNIQUE",
        ]:
            session.run(c)
        print("  ✓ Created constraints")

        # Service nodes
        for svc_name, meta in SERVICE_METADATA.items():
            deps = SERVICE_DEPENDENCIES.get(svc_name, [])
            session.run(
                """
                CREATE (s:Service {
                    name: $name, team: $team, tier: $tier,
                    depends_on: $depends_on
                })
                """,
                name=svc_name,
                team=meta["team"],
                tier=meta["tier"],
                depends_on=deps,
            )
        print(f"  ✓ Created {len(SERVICE_METADATA)} Service nodes")

        # Service dependency edges
        dep_count = 0
        for svc, upstreams in SERVICE_DEPENDENCIES.items():
            for upstream in upstreams:
                session.run(
                    """
                    MATCH (dependent:Service {name: $dep})
                    MATCH (upstream:Service {name: $up})
                    CREATE (dependent)-[:DEPENDS_ON]->(upstream)
                    """,
                    dep=svc,
                    up=upstream,
                )
                dep_count += 1
        print(f"  ✓ Created {dep_count} DEPENDS_ON relationships")

        # Event nodes
        for evt in events:
            session.run(
                """
                CREATE (e:Event {
                    id: $id,
                    timestamp: datetime($ts),
                    service: $service,
                    metric_name: $metric,
                    severity: $severity,
                    anomaly_type: $atype,
                    description: $desc,
                    z_score: $z,
                    current_mean: $cur,
                    baseline_mean: $bl_mean,
                    baseline_std: $bl_std
                })
                """,
                id=evt.id,
                ts=evt.timestamp.isoformat(),
                service=evt.service,
                metric=evt.metric_name,
                severity=evt.severity,
                atype=evt.anomaly_type,
                desc=evt.description,
                z=evt.z_score,
                cur=evt.current_mean,
                bl_mean=evt.baseline_mean,
                bl_std=evt.baseline_std,
            )
            # Link event to its service
            session.run(
                """
                MATCH (e:Event {id: $eid})
                MATCH (s:Service {name: $svc})
                CREATE (e)-[:OCCURRED_IN]->(s)
                """,
                eid=evt.id,
                svc=evt.service,
            )
        print(f"  ✓ Created {len(events)} Event nodes with service links")

        # Causal links
        for link in links:
            session.run(
                """
                MATCH (cause:Event {id: $from_id})
                MATCH (effect:Event {id: $to_id})
                CREATE (cause)-[:CAUSED {
                    mechanism: $mechanism,
                    confidence: $confidence,
                    lag_seconds: $lag,
                    reasoning: $reasoning
                }]->(effect)
                """,
                from_id=link.from_event_id,
                to_id=link.to_event_id,
                mechanism=link.mechanism,
                confidence=link.confidence,
                lag=link.lag_seconds,
                reasoning=link.reasoning,
            )
        print(f"  ✓ Created {len(links)} CAUSED relationships")

    return driver


# =============================================================================
# LAYER 4: ANALYTICAL QUERIES
# =============================================================================


def run_analysis(driver):
    """Run the causal analysis queries against the constructed graph."""
    print("\n[5/5] Running causal analysis queries...")

    with driver.session() as session:

        # ── GRAPH STATS ──
        nodes = session.run("MATCH (n) RETURN COUNT(n) AS c").single()["c"]
        rels = session.run("MATCH ()-[r]->() RETURN COUNT(r) AS c").single()["c"]
        causal_rels = session.run(
            "MATCH ()-[r:CAUSED]->() RETURN COUNT(r) AS c"
        ).single()["c"]
        max_depth_result = session.run("""
            MATCH path = (root:Event)-[:CAUSED*]->(leaf:Event)
            WHERE NOT ()-[:CAUSED]->(root) AND NOT (leaf)-[:CAUSED]->()
            RETURN MAX(length(path)) AS d
            """).single()["d"]

        print(
            f"\n  📈 GRAPH: {nodes} nodes, {rels} relationships ({causal_rels} causal)"
        )
        print(f"     Max causal chain depth: {max_depth_result}")

        # ── ROOT CAUSES ──
        result = session.run("""
            MATCH (root:Event)
            WHERE NOT ()-[:CAUSED]->(root)
            OPTIONAL MATCH (root)-[:CAUSED*1..]->(downstream:Event)
            WITH root, COUNT(DISTINCT downstream) AS impact
            RETURN root.id AS id, root.service AS service, root.metric_name AS metric,
                   root.anomaly_type AS shape, root.z_score AS z, root.description AS desc,
                   root.timestamp AS ts, impact
            ORDER BY impact DESC, root.timestamp ASC
            """)
        print(f"\n  🔍 ROOT CAUSES (no incoming causal edges):")
        for r in result:
            print(f"     [{r['shape']:<16}] {r['id']} in {r['service']}/{r['metric']}")
            print(f"       z={r['z']:.1f}, downstream impact: {r['impact']} events")
            print(f"       {r['desc']}")

        # ── FULL CAUSAL CHAINS ──
        result = session.run("""
            MATCH path = (root:Event)-[:CAUSED*1..]->(effect:Event)
            WHERE NOT ()-[:CAUSED]->(root)
            WITH root, effect, length(path) AS depth,
                 [rel IN relationships(path) | rel.mechanism] AS mechanisms,
                 REDUCE(acc = 1.0, rel IN relationships(path) | acc * rel.confidence) AS chain_conf
            RETURN root.id AS root_id, effect.id AS effect_id,
                   effect.service AS svc, effect.metric_name AS metric,
                   depth, mechanisms, round(chain_conf * 1000) / 1000 AS chain_conf
            ORDER BY root.timestamp, depth, effect.timestamp
            """)
        print(f"\n  📊 CAUSAL CHAINS (root → downstream effects):")
        print(f"     {'Effect':<10} {'Depth':<6} {'Conf':<8} {'Service':<20} Via")
        print(f"     {'─'*10} {'─'*5} {'─'*7} {'─'*19} {'─'*30}")
        for r in result:
            print(
                f"     {r['effect_id']:<10} {r['depth']:<6} {r['chain_conf']:<8} "
                f"{r['svc']:<20} {' → '.join(r['mechanisms'])}"
            )

        # ── BLAST RADIUS ──
        # Pick the earliest root cause event for the blast radius query
        earliest_root = session.run("""
            MATCH (root:Event)
            WHERE NOT ()-[:CAUSED]->(root)
            RETURN root.id AS id ORDER BY root.timestamp ASC LIMIT 1
            """).single()

        if earliest_root:
            root_id = earliest_root["id"]
            result = session.run(
                """
                MATCH (root:Event {id: $rid})-[:CAUSED*0..]->(downstream:Event)
                MATCH (downstream)-[:OCCURRED_IN]->(svc:Service)
                RETURN DISTINCT svc.name AS service, svc.team AS team, svc.tier AS tier,
                       COUNT(downstream) AS events
                ORDER BY svc.tier, events DESC
                """,
                rid=root_id,
            )
            print(f"\n  💥 BLAST RADIUS from {root_id}:")
            for r in result:
                print(
                    f"     [{r['tier']}] {r['service']:<22} team={r['team']:<10} events={r['events']}"
                )

        # ── CONVERGENT CAUSES ──
        result = session.run("""
            MATCH (cause:Event)-[r:CAUSED]->(convergent:Event)
            WITH convergent, COLLECT(cause.id) AS causes, COUNT(cause) AS num_causes
            WHERE num_causes > 1
            RETURN convergent.id AS id, convergent.service AS svc,
                   convergent.description AS desc, causes, num_causes
            """)
        convergent_records = list(result)
        if convergent_records:
            print(f"\n  🔀 CONVERGENT EVENTS (multiple causes → one effect):")
            for r in convergent_records:
                print(f"     {r['id']} in {r['svc']}:")
                print(
                    f"       ← caused by {r['num_causes']} events: {', '.join(r['causes'])}"
                )
        else:
            print(f"\n  🔀 CONVERGENT EVENTS: None detected (all chains are linear)")

        # ── COUNTERFACTUAL ──
        # "What if the first root cause had been caught immediately?"
        if earliest_root:
            result = session.run(
                """
                MATCH (root:Event {id: $rid})-[:CAUSED*1..]->(prevented:Event)
                MATCH (prevented)-[:OCCURRED_IN]->(svc:Service)
                RETURN prevented.id AS id, prevented.description AS desc,
                       svc.name AS service, prevented.severity AS severity
                ORDER BY prevented.timestamp
                """,
                rid=root_id,
            )
            prevented = list(result)
            print(
                f"\n  🔮 COUNTERFACTUAL: 'What if {root_id} had been auto-remediated instantly?'"
            )
            if prevented:
                print(
                    f"     These {len(prevented)} downstream events would NOT have occurred:"
                )
                for r in prevented:
                    print(f"     ✗ [{r['severity']:<8}] {r['id']} in {r['service']}")
            else:
                print(
                    f"     No downstream events — this root cause had no cascading effects."
                )

    driver.close()


# =============================================================================
# SYNTHETIC DATA GENERATOR (same scenario as before, simulates Datadog output)
# =============================================================================


def generate_incident_data() -> tuple[list[MetricPoint], list[tuple[str, str]]]:
    """
    Generates 10 minutes of synthetic metric data across 5 streams,
    simulating a cascading failure triggered by Postgres connection pool exhaustion.

    Returns: (data_points, list_of_streams)
    """
    random.seed(42)
    points = []
    t0 = INCIDENT_START

    def noisy(center, noise_pct=0.05):
        return max(0, center + center * noise_pct * random.gauss(0, 1))

    for sec in range(600):
        t = t0 + timedelta(seconds=sec)
        m = sec / 60.0  # minutes elapsed

        # ── POSTGRES: active connections ──
        # Normal ~20, saturates at 50 around T+2:30
        if m < 2.0:
            c = noisy(20, 0.1)
        elif m < 2.5:
            progress = (m - 2.0) / 0.5
            c = noisy(20 + 30 * progress, 0.05)
        elif m < 5.0:
            c = noisy(50, 0.02)
        else:
            c = noisy(30, 0.1)
        points.append(MetricPoint(t, "postgres-orders", "active_connections", c))

        # ── ORDERS-SERVICE: p99 latency ──
        # Normal ~45ms, spikes at T+3:00 due to PG starvation
        if m < 3.0:
            lat = noisy(45, 0.08)
        elif m < 3.5:
            lat = noisy(2300, 0.15)
        elif m < 5.0:
            progress = (m - 3.5) / 1.5
            lat = noisy(2300 - (2300 - 120) * progress, 0.1)
        else:
            lat = noisy(80, 0.08)
        points.append(MetricPoint(t, "orders-service", "p99_latency_ms", lat))

        # ── ORDERS-SERVICE: memory (MB) ──
        # Normal ~512MB, starts leaking at T+2:00
        if m < 2.0:
            mem = noisy(512, 0.02)
        else:
            mem = noisy(512 + (m - 2.0) * 50, 0.02)
        points.append(MetricPoint(t, "orders-service", "memory_mb", mem))

        # ── API-GATEWAY: error rate (%) ──
        # Normal ~0.5%, step change to ~12% at T+3:30
        if m < 3.5:
            err = noisy(0.5, 0.2)
        elif m < 7.0:
            err = noisy(12.0, 0.1)
        else:
            err = noisy(2.0, 0.15)
        points.append(MetricPoint(t, "api-gateway", "error_rate_pct", err))

        # ── AUTH-SERVICE: throughput (rps) ──
        # Normal ~500, drops to ~0 at T+4:00 (crash), restarts at T+4:30
        if m < 4.0:
            tput = noisy(500, 0.05)
        elif m < 4.5:
            tput = noisy(2, 0.5)
        elif m < 5.0:
            progress = (m - 4.5) / 0.5
            tput = noisy(500 * progress, 0.1)
        else:
            tput = noisy(500, 0.05)
        points.append(MetricPoint(t, "auth-service", "throughput_rps", tput))

    streams = [
        ("postgres-orders", "active_connections"),
        ("orders-service", "p99_latency_ms"),
        ("orders-service", "memory_mb"),
        ("api-gateway", "error_rate_pct"),
        ("auth-service", "throughput_rps"),
    ]

    return points, streams


# =============================================================================
# MAIN — Run the full pipeline
# =============================================================================


def main():
    print("=" * 78)
    print("  INCIDENT TIME MACHINE — Full Pipeline Trial Run")
    print("  Synthetic Metrics → Anomaly Detection → Causal Inference → Neo4j Graph")
    print("=" * 78)

    # ── LAYER 0: Generate data ──
    print("\n[1/5] Generating synthetic Datadog metrics...")
    points, streams = generate_incident_data()
    print(f"  ✓ {len(points)} data points across {len(streams)} metric streams")
    print(f"  ✓ 10-minute timeline, 1 sample/second per stream")
    print(f"  ✓ Scenario: PG pool exhaustion → cascading service failure")

    # ── LAYER 1: Anomaly detection ──
    print(f"\n[2/5] Running sliding window anomaly detection...")
    print(
        f"  Config: window={WINDOW_SIZE_SECONDS}s, slide={SLIDE_STEP_SECONDS}s, "
        f"baseline={BASELINE_WINDOW_COUNT} windows, z-threshold=±{Z_THRESHOLD}"
    )
    print(
        f"  Min absolute deviation: {MIN_ABSOLUTE_DEVIATION_PCT*100:.0f}% "
        f"(fixes tight-baseline false alarms)"
    )

    detector = AnomalyDetector()
    events = detector.detect_all(points, streams)

    print(f"\n  ✓ Detected {len(events)} anomaly events:")
    by_service = {}
    for e in events:
        by_service.setdefault(e.service, []).append(e)
    for svc, evts in by_service.items():
        shapes = {}
        for e in evts:
            shapes[e.anomaly_type] = shapes.get(e.anomaly_type, 0) + 1
        shape_str = ", ".join(f"{v}× {k}" for k, v in shapes.items())
        print(f"    {svc:<22} {len(evts)} events  ({shape_str})")

    # Show timeline of first anomaly per service
    print(f"\n  ⏱  First anomaly detected per service:")
    seen = set()
    for e in events:
        if e.service not in seen:
            seen.add(e.service)
            offset = (e.timestamp - INCIDENT_START).total_seconds()
            print(
                f"    T+{offset:>5.0f}s  {e.service:<22} {e.anomaly_type:<18} "
                f"z={e.z_score:>8.1f}  ({e.metric_name})"
            )

    # ── LAYER 2: Causal inference ──
    print(f"\n  Inferring causal links from service dependency graph...")
    causal_engine = CausalInferenceEngine(SERVICE_DEPENDENCIES, DOWNSTREAM_MAP)
    links = causal_engine.infer_links(events)

    print(f"  ✓ Inferred {len(links)} causal links:")
    for link in links:
        print(
            f"    {link.from_event_id} → {link.to_event_id}  "
            f"conf={link.confidence:.3f}  lag={link.lag_seconds:>5.0f}s  "
            f"mechanism={link.mechanism}"
        )

    # ── LAYER 3: Neo4j graph ──
    driver = build_neo4j_graph(events, links)

    # ── LAYER 4: Analysis ──
    run_analysis(driver)

    # ── Done ──
    print("\n" + "=" * 78)
    print("  ✅ Full pipeline trial complete!")
    print()
    print("  Open http://localhost:7474 in your browser and run:")
    print("    MATCH (n)-[r]->(m) RETURN n, r, m")
    print()
    print("  Or try these specific queries:")
    print("    // See only causal chains:")
    print("    MATCH (a:Event)-[r:CAUSED]->(b:Event) RETURN a, r, b")
    print()
    print("    // See service dependency graph:")
    print("    MATCH (a:Service)-[r:DEPENDS_ON]->(b:Service) RETURN a, r, b")
    print()
    print("    // Trace full cascade from a root cause:")
    print("    MATCH path=(root:Event)-[:CAUSED*]->(e:Event)")
    print("    WHERE NOT ()-[:CAUSED]->(root)")
    print("    RETURN path")
    print("=" * 78)


if __name__ == "__main__":
    main()
