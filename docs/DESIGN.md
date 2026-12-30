# Design notes

How the pieces fit, and why each one is built the way it is. Written to be walked through in
an interview: every section names the problem, the design, and the evidence it works.

## 1. One drone's loop

```mermaid
flowchart LR
  S[Sense<br/>lidar 10 Hz, thermal blobs] --> M[Map<br/>own log-odds layer<br/>+ thermal-sweep layer]
  M --> F[Fuse<br/>sum of all layers I hold]
  F --> P[Plan<br/>frontiers, auction,<br/>battery check]
  P --> C[Control<br/>pursuit + braking]
  C --> D[Dynamics<br/>quadrotor outer loop]
  D --> S
  R((Radio)) <--> M
```

Everything a drone decides uses its own position *estimate*; the physics, sensors and radio use
ground truth. That split is what makes the drift experiments honest.

## 2. Mapping and "search, not mapping"

Each cell holds log-odds $\ell = \log\frac{p}{1-p}$ of being solid. A beam lowers every cell it
passes ($\ell \mathrel{-}= 0.7$) and raises the cell it ends in ($\ell \mathrel{+}= 1.2$),
clipped to $[-4, 4]$.

The lidar sees 6 m but the thermal camera only 4 m, so a second layer records which cells the
thermal camera has swept. Frontiers (free cells next to unknown) are computed against that
layer, so a room seen from its doorway still counts as unsearched. This alone raised victims
found from 83% to 94% for one drone.

## 3. Sharing maps without a server (a CRDT)

**Problem:** drones meet and lose each other constantly; messages are lost, repeated, late, or
arrive through a third drone. Any scheme that needs "the latest map" from a central place breaks.

**Design:** each drone writes only its *own* layer. Every 2 m x 2 m block of every layer carries a
version number that only its owner increases. A node keeps a copy of every layer it has heard
of, and plans on their sum.

```mermaid
sequenceDiagram
  participant A as Drone A
  participant B as Drone B
  A->>B: version entries changed since last contact
  B->>A: version entries changed since last contact
  A->>B: blocks where A holds a newer version (any owner)
  B->>A: blocks where B holds a newer version (any owner)
  Note over A,B: apply rule: keep a block only if its version is higher
```

Because each layer has a single writer, "higher version wins" is a join on a semilattice:
merging is commutative, associative and idempotent. Order, duplicates and relays don't matter,
and nodes that can reach each other through any chain of contacts converge.

**Evidence:** `tests/test_crdt.py` throws random writes, lossy partial syncs, duplicate and
out-of-order deliveries and stale packets at 4-5 nodes over 25 seeds, then checks that every
node holds exactly every owner's latest layer. The sum of layers is also the right Bayesian
fusion, since each drone's observations are independent evidence.

**Cost:** first contact swaps full version tables; later contacts only send entries that changed.
A block is never sent twice to the same node, even when it already arrived through someone else.

**Publishing less:** at first every scan bumped the version of every block it touched, even when
the cells were already saturated and nothing changed. Now the owner keeps the snapshot it last
published and bumps a block only when some cell moved more than 0.5 in log-odds or was newly swept,
and teammates always receive that snapshot (never the live layer), so every node still converges
to exactly the same data. That cut radio traffic by 37% with identical coverage.

**Scaling:** every drone needs every other drone's updates, so total traffic grows faster than
the team (15 MB for 2 drones to 297 MB for 10 on the large building). Past about 8 drones the
team stops getting faster while traffic keeps growing, which is the point where a real system
would move to sending fused summaries or limiting who syncs with whom.

## 4. Who goes where

Each frontier cluster $c$ gets a utility for drone $r$:

$$U_{rc} = g_c \, e^{-\lambda d_{rc}}$$

where $g_c$ is the unswept area near the cluster, $d_{rc}$ the path cost from Dijkstra on the
shared costmap and $\lambda = 0.12\,\mathrm{m}^{-1}$.

- **Goal claims:** each drone discounts clusters within 4 m of goals teammates announced.
- **Greedy auction:** every drone runs the same greedy assignment over all (drone, cluster) pairs
  on the shared map: the best pair wins, both leave, nearby clusters lose most of their value,
  repeat until this drone wins. Because everyone computes on nearly the same map, they agree
  without extra messages. Teammates' current goals get the same hysteresis bonus as one's own, so
  the auction doesn't reassign work someone is already halfway through.

Over 24 worlds: claims help most for 2 drones (189 s to 152 s to 90% coverage); the auction wins
at 6 (101 s vs 118 s) and cuts drone-to-drone close calls by about 30%.

## 5. Radio through rubble

$$L(d) = L_0 + 10\,n\log_{10} d + w \cdot \text{walls crossed}$$

with $L_0 = 40$ dB, $n = 2.2$, $w = 12$ dB, budget 80 dB, and packets dropped with rising
probability in the last 6 dB. Two walls already cut the range to about 5 m.

Teammates' status (position, goal, mode) gossips hop by hop alongside map blocks, newest wins,
so the base and relays know where explorers are even out of direct range.

## 6. Getting the news out: report trips vs relays

- **Report trip:** a drone holding a victim the base hasn't heard of for 20 s, with no path to the
  base for 5 s, flies home until any link (direct or via a teammate) is back.
- **Relay drone:** walks the route from its anchor (the base, or the relay ahead of it) toward
  the explorers' centroid and hovers at the farthest point whose link back to the anchor,
  judged with walls from the *shared map*, keeps a 6 dB margin.

Report trips halve the delay (37 s to 16 s) but cost exploration time. Two relays get it to 8 s
while the explorers never stop exploring.

## 7. Batteries

A drone turns back when

$$E_{\text{left}} < \frac{L_{\text{home}}}{\bar v}\,(1 + k)\,m + E_{\text{reserve}}$$

where $L_{\text{home}}$ is the length of a real path home on the shared map (recomputed every 2 s),
$\bar v$ is the speed this drone has actually averaged in this building (braking, corners and
traffic make it well below the top speed; using the top speed killed drones in testing),
$k$ the extra drain at speed and $m = 1.5$ a safety margin. At the entry the pack is swapped (45 s)
and the drone relaunches into the shared map it left.

## 8. Victims without ground-truth ids

The thermal camera returns warm blobs: a position and a "looks like a person" score. Each world
also has warm decoys (hot pipes, embers). A blob joins the nearest track within 1 m or starts a
new one; a track becomes a report after 3 views with a mean score above 0.55. Tracks merge across
the team by position, and each keeps the ids of the detections it counted so a relayed track is
never counted twice. Because every object is seen dozens of times, the hit count barely matters;
the score threshold is what cuts false reports from 3.9 to 0.75 per mission.

## 9. Localization

Odometry measures velocity with a slowly wandering bias, so the estimate drifts (meters within
minutes). Each scan, a correlative matcher tries a $13 \times 13$ grid of offsets ($\pm 0.3$ m) and
keeps the one where scan endpoints land on the most wall evidence in the fused map, preferring
small corrections on ties. Without it, ~80% of mapped walls are false and coverage collapses;
with it the error stays around 3 cm.

## 10. Testing approach

- Unit tests for each sensor, the mapper, the planner, the dynamics and the battery rule.
- Property tests for map sharing (above).
- Every benchmark run writes its config, environment, per-episode metrics and curves under
  `runs/`, and `scripts/report.py` rebuilds every table and plot from those files.
- GitHub Actions runs the tests on every push.
