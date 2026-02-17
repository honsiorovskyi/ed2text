#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""ed2text — convert Excalidraw JSON diagrams to structured, LLM-friendly text.

Builds a directed graph from arrow connections, detects connected components,
classifies their topology (linear chain / DAG / cyclic), and presents each
component as an indented flow.  Elements not connected by any arrow are listed
separately with proximity hints.

Several optional heuristics improve output quality for "sloppy" hand-drawn
diagrams: proximity-based arrow resolution, visual containment inference,
inter-group connection detection, group label matching, and annotation
separation.  Each heuristic can be toggled independently (see --help).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

BINDING_MODES = ("auto", "strict", "fallback", "proximity")


DEFAULT_GROUP_THRESHOLD = 500  # px – padding around component bboxes
DEFAULT_GROUP_LABEL_MIN_SIZE = 80  # px – min fontSize to be a group label


@dataclass
class Config:
    binding_mode: str = "auto"
    proximity_threshold: float = 50
    ambiguity_tolerance: float = 30
    ids_only: bool = False
    id_short_len: int = 8
    group_threshold: float = DEFAULT_GROUP_THRESHOLD
    group_label_min_size: float = DEFAULT_GROUP_LABEL_MIN_SIZE
    # Heuristic toggles (all on by default)
    proximity: bool = True
    visual_containment: bool = True
    group_detection: bool = True
    group_labels: bool = True
    annotation_detection: bool = True


# ═══════════════════════════════════════════════════════════════════════════
# Colour helpers — map hex codes to human-readable names via heuristic
#
# Instead of a hardcoded mapping we match the input colour to the nearest
# entry in the standard Excalidraw palette (from excalidraw repo:
# packages/common/src/colors.ts).  The palette originates from Open Color
# and contains 12 colour families × 5 shades (weight 50→800) plus black,
# white and transparent.
#
# Shade 0–1 (light tints, typically used for fills) get a "light-" prefix;
# shades 2–4 (the recognisable hue, typically used for strokes) keep the
# bare family name.
# ═══════════════════════════════════════════════════════════════════════════

# Excalidraw standard palette — family → [shade0 … shade4]  (lightest→darkest)
_EXCALIDRAW_PALETTE: dict[str, list[str]] = {
    "gray":   ["#f8f9fa", "#e9ecef", "#ced4da", "#868e96", "#343a40"],
    "red":    ["#fff5f5", "#ffc9c9", "#ff8787", "#fa5252", "#e03131"],
    "pink":   ["#fff0f6", "#fcc2d7", "#f783ac", "#e64980", "#c2255c"],
    "purple": ["#f8f0fc", "#eebefa", "#da77f2", "#be4bdb", "#9c36b5"],
    "violet": ["#f3f0ff", "#d0bfff", "#9775fa", "#7950f2", "#6741d9"],
    "blue":   ["#e7f5ff", "#a5d8ff", "#4dabf7", "#228be6", "#1971c2"],
    "cyan":   ["#e3fafc", "#99e9f2", "#3bc9db", "#15aabf", "#0c8599"],
    "teal":   ["#e6fcf5", "#96f2d7", "#38d9a9", "#12b886", "#099268"],
    "green":  ["#ebfbee", "#b2f2bb", "#69db7c", "#40c057", "#2f9e44"],
    "yellow": ["#fff9db", "#ffec99", "#ffd43b", "#fab005", "#f08c00"],
    "orange": ["#fff4e6", "#ffd8a8", "#ffa94d", "#fd7e14", "#e8590c"],
    "bronze": ["#f8f1ee", "#eaddd7", "#d2bab0", "#a18072", "#846358"],
}

# Shade index → display prefix.
_SHADE_PREFIX: list[str] = ["light-", "light-", "", "", ""]


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    """Parse ``#RRGGBB`` (or ``#RRGGBBAA``) → ``(r, g, b)``."""
    h = h.lstrip("#")
    if len(h) >= 8:          # RRGGBBAA — ignore alpha
        h = h[:6]
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_dist_sq(a: tuple[int, int, int], b: tuple[int, int, int]) -> int:
    """Squared Euclidean distance in RGB space."""
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


# Pre-built lookup table: (human_name, rgb_tuple).
# Built once at import time; the hot path is a simple linear scan.
_PALETTE_LOOKUP: list[tuple[str, tuple[int, int, int]]] = []

for _fam, _shades in _EXCALIDRAW_PALETTE.items():
    for _si, _hex in enumerate(_shades):
        _PALETTE_LOOKUP.append(
            (f"{_SHADE_PREFIX[_si]}{_fam}", _hex_to_rgb(_hex))
        )

# Fixed entries
_PALETTE_LOOKUP.append(("black", (0x1E, 0x1E, 0x1E)))
_PALETTE_LOOKUP.append(("black", (0x00, 0x00, 0x00)))
_PALETTE_LOOKUP.append(("white", (0xFF, 0xFF, 0xFF)))

# Max squared distance to accept a match.  Roughly 65 per channel on avg.
_MAX_MATCH_DIST_SQ = 65 * 65 * 3  # 12675

# Clean up module-level temporaries
del _fam, _shades, _si, _hex


def _colour_name(raw: str | None) -> str | None:
    """Map a hex colour string to the nearest Excalidraw palette name.

    Returns ``None`` for transparent / empty, a human-readable name for
    recognised colours, or the original hex string for colours too far
    from any palette entry.
    """
    if not raw:
        return None
    cleaned = raw.lower().strip()
    if cleaned in ("transparent", ""):
        return None
    try:
        rgb = _hex_to_rgb(cleaned)
    except (ValueError, IndexError):
        return raw                   # not parseable → show as-is

    best_name: str = raw
    best_d: int = _MAX_MATCH_DIST_SQ + 1
    for name, prgb in _PALETTE_LOOKUP:
        d = _rgb_dist_sq(rgb, prgb)
        if d < best_d:
            best_d = d
            best_name = name
            if d == 0:
                break                # exact hit
    return best_name if best_d <= _MAX_MATCH_DIST_SQ else raw


# ═══════════════════════════════════════════════════════════════════════════
# Style descriptors
# ═══════════════════════════════════════════════════════════════════════════

def _node_style(el: dict) -> str:
    """Return e.g. ``(rectangle, dashed, red, light-blue fill)``."""
    parts: list[str] = [el.get("type", "unknown")]

    ss = el.get("strokeStyle", "solid")
    if ss != "solid":
        parts.append(ss)

    sc = _colour_name(el.get("strokeColor"))
    if sc and sc != "black":
        parts.append(sc)

    fc = _colour_name(el.get("backgroundColor"))
    if fc:
        parts.append(f"{fc} fill")

    if el.get("locked"):
        parts.append("locked")

    return "(" + ", ".join(parts) + ")"


def _edge_meta(edge: "Edge") -> str:
    """Return e.g. ``  [via "label", dashed, red, guessed]`` or ``""``."""
    parts: list[str] = []

    if edge.label:
        parts.append(f'via "{edge.label}"')

    ss = edge.raw.get("strokeStyle", "solid")
    if ss != "solid":
        parts.append(ss)

    sw = edge.raw.get("strokeWidth", 2)
    if sw > 2:
        parts.append("thick")

    sc = _colour_name(edge.raw.get("strokeColor"))
    if sc and sc != "black":
        parts.append(sc)

    if edge.source_guessed or edge.target_guessed:
        parts.append("guessed")

    return "  [" + ", ".join(parts) + "]" if parts else ""


# ═══════════════════════════════════════════════════════════════════════════
# Geometry helpers
# ═══════════════════════════════════════════════════════════════════════════

def _bbox_dist(px: float, py: float, el: dict) -> float:
    ex, ey = el.get("x", 0), el.get("y", 0)
    ew, eh = el.get("width", 0), el.get("height", 0)
    dx = max(ex - px, 0.0, px - (ex + ew))
    dy = max(ey - py, 0.0, py - (ey + eh))
    return math.hypot(dx, dy)


def _center_dist(px: float, py: float, el: dict) -> float:
    cx = el.get("x", 0) + el.get("width", 0) / 2
    cy = el.get("y", 0) + el.get("height", 0) / 2
    return math.hypot(px - cx, py - cy)


def _center(el: dict) -> tuple[float, float]:
    return (
        el.get("x", 0) + el.get("width", 0) / 2,
        el.get("y", 0) + el.get("height", 0) / 2,
    )


def _arrow_endpoint(arrow: dict, which: str) -> tuple[float, float]:
    pts = arrow.get("points", [[0, 0], [100, 0]])
    pt = pts[0] if which == "start" else pts[-1]
    return (arrow.get("x", 0) + pt[0], arrow.get("y", 0) + pt[1])


def _arrow_length(arrow: dict) -> float:
    sx, sy = _arrow_endpoint(arrow, "start")
    ex, ey = _arrow_endpoint(arrow, "end")
    return math.hypot(ex - sx, ey - sy)


# ═══════════════════════════════════════════════════════════════════════════
# Binding resolution — proximity heuristic
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Endpoint:
    ids: list[str]
    guessed: bool

    @property
    def resolved(self) -> bool:
        return bool(self.ids)

    @classmethod
    def confirmed(cls, eid: str) -> Endpoint:
        return cls([eid], False)

    @classmethod
    def unresolved(cls) -> Endpoint:
        return cls([], False)

    @classmethod
    def guess(cls, ids: list[str]) -> Endpoint:
        return cls(ids, True)


def _find_nearby(px, py, candidates, threshold):
    hits = []
    for el in candidates:
        if _bbox_dist(px, py, el) <= threshold:
            hits.append((el.get("id", "?"), _center_dist(px, py, el)))
    hits.sort(key=lambda t: t[1])
    return hits


def _pick(nearby, cfg):
    best = nearby[0][1]
    return [eid for eid, cd in nearby if cd <= best + cfg.ambiguity_tolerance]


def _guess_ep(arrow, which, cands, cfg):
    px, py = _arrow_endpoint(arrow, which)
    nearby = _find_nearby(px, py, cands, cfg.proximity_threshold)
    return Endpoint.guess(_pick(nearby, cfg)) if nearby else Endpoint.unresolved()


def _resolve_ep(binding, arrow, which, cands, cfg):
    mode = cfg.binding_mode

    # When proximity heuristic is disabled, force strict mode
    if not cfg.proximity:
        mode = "strict"

    bound = (binding.get("elementId") if binding else None) or None

    if mode == "strict":
        return Endpoint.confirmed(bound) if bound else Endpoint.unresolved()

    if mode == "fallback":
        if bound:
            return Endpoint.confirmed(bound)
        return _guess_ep(arrow, which, cands, cfg)

    if mode == "proximity":
        return _guess_ep(arrow, which, cands, cfg)

    # auto
    px, py = _arrow_endpoint(arrow, which)
    nearby = _find_nearby(px, py, cands, cfg.proximity_threshold)
    if not nearby:
        return Endpoint.confirmed(bound) if bound else Endpoint.unresolved()
    if nearby[0][0] == bound:
        return Endpoint.confirmed(bound)
    return Endpoint.guess(_pick(nearby, cfg))


# ═══════════════════════════════════════════════════════════════════════════
# Graph data models
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Node:
    id: str
    label: str          # full human-readable text
    raw: dict


@dataclass
class Edge:
    id: str
    source_id: str | None
    target_id: str | None
    source_guessed: bool
    target_guessed: bool
    label: str | None   # arrow text
    raw: dict


# ═══════════════════════════════════════════════════════════════════════════
# Visual-containment heuristic
# ═══════════════════════════════════════════════════════════════════════════

def _detect_visual_labels(
    elements: list[dict],
    contained_text: dict[str, str],
    contained_ids: set[str],
) -> tuple[dict[str, str], set[str]]:
    """Find text elements visually inside shapes that lack a formal binding.

    For each shape (rectangle / ellipse / diamond) that has no
    ``containerId``-based label, check whether any standalone text
    element's centre falls inside its bounding box.  If so, pick the
    *shortest* (then nearest-to-centre) text as the shape's label.

    Returns ``(visual_text, visual_ids)`` where *visual_text* maps
    shape IDs to their inferred label text and *visual_ids* is the set
    of text element IDs consumed.
    """
    visual_text: dict[str, str] = {}
    visual_ids: set[str] = set()

    shapes = [
        el for el in elements
        if el.get("type") in ("rectangle", "ellipse", "diamond")
        and el.get("id") not in contained_text
    ]
    texts = [
        el for el in elements
        if el.get("type") == "text"
        and el.get("id") not in contained_ids
        and not el.get("containerId")
        and el.get("text")
    ]

    for shape in shapes:
        sx, sy = shape.get("x", 0), shape.get("y", 0)
        sw, sh = shape.get("width", 0), shape.get("height", 0)
        scx, scy = sx + sw / 2, sy + sh / 2
        cands: list[tuple[float, int, str, str]] = []
        for t in texts:
            tcx = t["x"] + t.get("width", 0) / 2
            tcy = t["y"] + t.get("height", 0) / 2
            if sx <= tcx <= sx + sw and sy <= tcy <= sy + sh:
                d = math.hypot(tcx - scx, tcy - scy)
                cands.append((d, len(t["text"]), t["id"], t["text"]))
        if cands:
            cands.sort(key=lambda c: (c[1], c[0]))  # shortest, then nearest
            visual_text[shape["id"]] = cands[0][3]
            visual_ids.add(cands[0][2])

    return visual_text, visual_ids


# ═══════════════════════════════════════════════════════════════════════════
# Graph construction
# ═══════════════════════════════════════════════════════════════════════════

def _build_graph(
    elements: list[dict], cfg: Config
) -> tuple[dict[str, Node], list[Edge], list[dict]]:
    """Return ``(nodes, edges, unresolved_arrows)``.

    ``unresolved_arrows`` contains raw arrow dicts where neither endpoint
    could be matched to a node — candidates for group-level connections.
    """
    elements = [el for el in elements if not el.get("isDeleted", False)]

    # Contained-text map: parent_id → first child's text
    contained_text: dict[str, str] = {}
    contained_ids: set[str] = set()
    for el in elements:
        cid = el.get("containerId")
        if cid and el.get("text"):
            contained_ids.add(el["id"])
            if cid not in contained_text:
                contained_text[cid] = el["text"]

    # ── Visual-containment heuristic ────────────────────────────
    # Text whose center is inside a shape but has no formal
    # containerId.  Pick the shortest text nearest the shape's center
    # as the label.  Gated by ``cfg.visual_containment``.
    visual_text: dict[str, str] = {}  # parent_id → label
    visual_ids: set[str] = set()      # text IDs consumed as visual labels
    if cfg.visual_containment:
        visual_text, visual_ids = _detect_visual_labels(
            elements, contained_text, contained_ids,
        )

    # Nodes: every non-arrow, non-contained, non-visual-label element
    nodes: dict[str, Node] = {}
    for el in elements:
        eid = el.get("id", "?")
        if el.get("type") == "arrow" or eid in contained_ids:
            continue
        if eid in visual_ids:
            continue  # consumed as a visual label for a shape

        label = el.get("text")
        if not label:
            lbl = el.get("label")
            if isinstance(lbl, dict):
                label = lbl.get("text")
        if not label:
            label = contained_text.get(eid)
        if not label:
            label = visual_text.get(eid)
        if label:
            label = " ".join(label.split())
        else:
            label = el.get("type", "unknown")

        nodes[eid] = Node(id=eid, label=label, raw=el)

    # Binding candidates (same pool used for proximity search)
    bind_cands = [
        el for el in elements
        if el.get("type") != "arrow"
        and not el.get("containerId")
        and el.get("id") not in visual_ids
    ]

    # Edges: one per arrow (expanded for ambiguous endpoints)
    edges: list[Edge] = []
    unresolved_arrows: list[dict] = []
    for el in elements:
        if el.get("type") != "arrow":
            continue

        src_ep = _resolve_ep(
            el.get("startBinding"), el, "start", bind_cands, cfg,
        )
        tgt_ep = _resolve_ep(
            el.get("endBinding"), el, "end", bind_cands, cfg,
        )

        # Validate IDs exist in our node set
        src_ep.ids = [i for i in src_ep.ids if i in nodes]
        tgt_ep.ids = [i for i in tgt_ep.ids if i in nodes]

        # Arrow label (text / label / contained-text on the arrow)
        alabel = el.get("text")
        if not alabel:
            al = el.get("label")
            if isinstance(al, dict):
                alabel = al.get("text")
        if not alabel:
            alabel = contained_text.get(el.get("id"))
        if alabel:
            alabel = " ".join(alabel.split())

        srcs = src_ep.ids or [None]
        tgts = tgt_ep.ids or [None]
        if srcs == [None] and tgts == [None]:
            # Neither end resolved — candidate for group-level connection
            unresolved_arrows.append(el)
            continue
        for s in srcs:
            for t in tgts:
                if s is None and t is None:
                    continue
                edges.append(Edge(
                    id=el.get("id", "?"),
                    source_id=s, target_id=t,
                    source_guessed=src_ep.guessed,
                    target_guessed=tgt_ep.guessed,
                    label=alabel, raw=el,
                ))

    return nodes, edges, unresolved_arrows


# ═══════════════════════════════════════════════════════════════════════════
# Graph analysis
# ═══════════════════════════════════════════════════════════════════════════

def _find_components(
    node_ids: set[str], edges: list[Edge],
) -> tuple[list[set[str]], set[str]]:
    """Return (components, unconnected_ids).  Components are sets of node IDs
    reachable from each other via fully-resolved edges (treated as
    undirected)."""
    adj: dict[str, set[str]] = defaultdict(set)
    connected: set[str] = set()
    for e in edges:
        if e.source_id and e.target_id:
            adj[e.source_id].add(e.target_id)
            adj[e.target_id].add(e.source_id)
            connected.update((e.source_id, e.target_id))

    visited: set[str] = set()
    components: list[set[str]] = []
    for nid in sorted(connected):
        if nid in visited:
            continue
        comp: set[str] = set()
        stack = [nid]
        while stack:
            n = stack.pop()
            if n in visited:
                continue
            visited.add(n)
            comp.add(n)
            for nb in adj[n]:
                if nb not in visited:
                    stack.append(nb)
        components.append(comp)

    unconnected = node_ids - connected
    return components, unconnected


def _topo_sort(nids: set[str], edges: list[Edge]) -> tuple[list[str], bool]:
    """Kahn's algorithm → (order, has_cycle)."""
    in_deg: dict[str, int] = {n: 0 for n in nids}
    adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.source_id in nids and e.target_id in nids and e.source_id != e.target_id:
            adj[e.source_id].append(e.target_id)
            in_deg[e.target_id] = in_deg.get(e.target_id, 0) + 1

    queue = sorted(n for n in nids if in_deg[n] == 0)
    order: list[str] = []
    while queue:
        n = queue.pop(0)
        order.append(n)
        for nb in adj[n]:
            in_deg[nb] -= 1
            if in_deg[nb] == 0:
                queue.append(nb)
        queue.sort()
    return order, len(order) < len(nids)


def _find_back_edges(nids: set[str], edges: list[Edge]) -> set[str]:
    """Return IDs of edges that are back-edges (cycle indicators)."""
    adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for e in edges:
        if (e.source_id in nids and e.target_id in nids
                and e.source_id != e.target_id):
            adj[e.source_id].append((e.target_id, e.id))

    WHITE, GRAY, BLACK = 0, 1, 2
    colour = {n: WHITE for n in nids}
    back: set[str] = set()

    def dfs(n: str) -> None:
        colour[n] = GRAY
        for nb, eid in adj[n]:
            if colour[nb] == GRAY:
                back.add(eid)
            elif colour[nb] == WHITE:
                dfs(nb)
        colour[n] = BLACK

    for n in sorted(nids):
        if colour[n] == WHITE:
            dfs(n)
    return back


@dataclass
class CompInfo:
    topology: str          # "linear" | "DAG" | "cyclic"
    roots: list[str]
    sinks: list[str]
    self_loops: list[Edge]
    back_edge_ids: set[str]
    n_nodes: int
    n_edges: int


def _classify(nids: set[str], edges: list[Edge]) -> CompInfo:
    self_loops = [e for e in edges
                  if e.source_id == e.target_id
                  and e.source_id in nids]
    non_self = [e for e in edges
                if e.source_id != e.target_id
                and e.source_id in nids and e.target_id in nids]

    has_in: set[str] = set()
    has_out: set[str] = set()
    out_deg: dict[str, int] = defaultdict(int)
    in_deg: dict[str, int] = defaultdict(int)
    for e in non_self:
        has_in.add(e.target_id)
        has_out.add(e.source_id)
        out_deg[e.source_id] += 1
        in_deg[e.target_id] += 1

    roots = sorted(nids - has_in)
    sinks = sorted(nids - has_out)

    _, has_cycle = _topo_sort(nids, non_self)
    back_ids = _find_back_edges(nids, non_self) if has_cycle else set()

    if has_cycle:
        topo = "cyclic"
    elif (len(roots) == 1 and len(sinks) == 1
          and all(out_deg[n] <= 1 for n in nids)
          and all(in_deg[n] <= 1 for n in nids)):
        topo = "linear"
    else:
        topo = "DAG"

    return CompInfo(
        topology=topo, roots=roots, sinks=sinks,
        self_loops=self_loops, back_edge_ids=back_ids,
        n_nodes=len(nids), n_edges=len(non_self) + len(self_loops),
    )


# ═══════════════════════════════════════════════════════════════════════════
# Group detection — resolve arrows between component clusters
# ═══════════════════════════════════════════════════════════════════════════

Bbox = tuple[float, float, float, float]  # minx, miny, maxx, maxy


def _comp_bbox(comp: set[str], nodes: dict[str, Node]) -> Bbox:
    """Bounding box of all nodes in a component."""
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    for nid in comp:
        n = nodes.get(nid)
        if not n:
            continue
        r = n.raw
        x, y = r.get("x", 0), r.get("y", 0)
        w, h = r.get("width", 0), r.get("height", 0)
        min_x = min(min_x, x)
        min_y = min(min_y, y)
        max_x = max(max_x, x + w)
        max_y = max(max_y, y + h)
    return (min_x, min_y, max_x, max_y)


def _bbox_dist_pt(px: float, py: float, bb: Bbox) -> float:
    """Distance from point to a bounding box (0 if inside)."""
    dx = max(bb[0] - px, 0.0, px - bb[2])
    dy = max(bb[1] - py, 0.0, py - bb[3])
    return math.hypot(dx, dy)


def _find_comp_at(
    px: float, py: float,
    bboxes: list[Bbox],
    threshold: float,
) -> int | None:
    """Return the index of the component whose bbox is nearest to *point*,
    or ``None`` if nothing is within *threshold*."""
    best_i: int | None = None
    best_d = threshold + 1
    for i, bb in enumerate(bboxes):
        d = _bbox_dist_pt(px, py, bb)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


@dataclass
class GroupEdge:
    source_idx: int | None
    target_idx: int | None
    raw: dict  # original arrow element


def _detect_group_connections(
    components: list[set[str]],
    nodes: dict[str, Node],
    unresolved_arrows: list[dict],
    partial_edges: list[Edge],
    unconnected: set[str],
    all_arrows: list[dict],
    cfg: Config,
) -> tuple[list[GroupEdge], list[Bbox], list[Edge]]:
    """Try to resolve unbound arrows to component-level connections.

    **Pass 1** — fully unresolved arrows (both ends matched nothing).

    **Pass 2** — partial edges whose resolved end is a *standalone* element
    (not inside any component) AND the raw arrow has *no* bindings AND the
    arrow is "long" (≥ 2× median arrow length).  These are likely inter-group
    connectors that happened to start/end near a standalone annotation.

    Returns ``(group_edges, comp_bboxes, partial_remaining)`` where
    *partial_remaining* is the subset of *partial_edges* that were NOT
    promoted to group connections.
    """
    bboxes = [_comp_bbox(c, nodes) for c in components]
    group_edges: list[GroupEdge] = []

    # ── Pass 1: fully unresolved arrows ──────────────────────────
    for arrow in unresolved_arrows:
        sx, sy = _arrow_endpoint(arrow, "start")
        ex, ey = _arrow_endpoint(arrow, "end")

        si = _find_comp_at(sx, sy, bboxes, cfg.group_threshold)
        ti = _find_comp_at(ex, ey, bboxes, cfg.group_threshold)

        # Must resolve to at least one component, and not the same one
        if si is None and ti is None:
            continue
        if si == ti:
            continue  # intra-group unresolved arrow, skip for now
        group_edges.append(GroupEdge(source_idx=si, target_idx=ti, raw=arrow))

    # ── Pass 2: partial edges from long unbound arrows ───────────
    # Compute length statistics for all arrows in the scene
    if all_arrows:
        lengths = sorted(_arrow_length(a) for a in all_arrows)
        median_len = lengths[len(lengths) // 2]
        long_threshold = median_len * 2
    else:
        long_threshold = math.inf

    promoted: set[str] = set()  # edge IDs promoted to group connections
    for edge in partial_edges:
        raw = edge.raw
        # Only consider arrows that are unbound in the original JSON
        if raw.get("startBinding") or raw.get("endBinding"):
            continue
        # Only consider long arrows
        if _arrow_length(raw) < long_threshold:
            continue
        # The resolved end must be standalone (not in any component)
        resolved_nid = edge.source_id or edge.target_id
        if resolved_nid and resolved_nid not in unconnected:
            continue

        sx, sy = _arrow_endpoint(raw, "start")
        ex, ey = _arrow_endpoint(raw, "end")
        si = _find_comp_at(sx, sy, bboxes, cfg.group_threshold)
        ti = _find_comp_at(ex, ey, bboxes, cfg.group_threshold)

        if si is not None and ti is not None and si != ti:
            group_edges.append(GroupEdge(
                source_idx=si, target_idx=ti, raw=raw,
            ))
            promoted.add(edge.id)

    partial_remaining = [e for e in partial_edges if e.id not in promoted]
    return group_edges, bboxes, partial_remaining


def _match_group_labels(
    standalone_ids: set[str],
    nodes: dict[str, Node],
    bboxes: list[Bbox],
    cfg: Config,
) -> dict[int, str]:
    """Match large standalone text to the nearest component as a label.

    Returns ``{component_index: label_text}``.  Also removes matched labels
    from *standalone_ids* (mutates in place) so they don't clutter output."""
    labels: dict[int, tuple[str, float, str]] = {}  # idx → (text, dist, nid)

    for nid in list(standalone_ids):
        node = nodes.get(nid)
        if not node:
            continue
        r = node.raw
        if r.get("type") != "text":
            continue
        fs = r.get("fontSize", 0)
        if fs < cfg.group_label_min_size:
            continue

        px, py = _center(r)
        best_i: int | None = None
        best_d = math.inf
        for i, bb in enumerate(bboxes):
            d = _bbox_dist_pt(px, py, bb)
            if d < best_d:
                best_d = d
                best_i = i

        if best_i is None:
            continue

        text = " ".join(node.label.split())
        # Keep the closest label per component
        if best_i not in labels or best_d < labels[best_i][1]:
            labels[best_i] = (text, best_d, nid)

    result: dict[int, str] = {}
    for idx, (text, _d, nid) in labels.items():
        result[idx] = text
        standalone_ids.discard(nid)

    return result


def _group_name(
    idx: int,
    label_map: dict[int, str],
    default_prefix: str = "Component",
) -> str:
    if idx in label_map:
        return f'"{label_map[idx]}"'
    return f"{default_prefix} {idx + 1}"


def _group_edge_meta(raw: dict) -> str:
    """Edge metadata for a group-level arrow (from raw element dict)."""
    parts: list[str] = []

    ss = raw.get("strokeStyle", "solid")
    if ss != "solid":
        parts.append(ss)

    sw = raw.get("strokeWidth", 2)
    if sw > 2:
        parts.append("thick")

    sc = _colour_name(raw.get("strokeColor"))
    if sc and sc != "black":
        parts.append(sc)

    return "  [" + ", ".join(parts) + "]" if parts else ""


# ═══════════════════════════════════════════════════════════════════════════
# Spatial sorting
# ═══════════════════════════════════════════════════════════════════════════

def _spatial_key(nid: str, nodes: dict[str, Node]):
    node = nodes.get(nid)
    if not node:
        return (0, 0.0)
    return (int(node.raw.get("y", 0)) // 50, node.raw.get("x", 0.0))


def _sort_spatial(nids, nodes):
    return sorted(nids, key=lambda n: _spatial_key(n, nodes))


# ═══════════════════════════════════════════════════════════════════════════
# Formatting helpers
# ═══════════════════════════════════════════════════════════════════════════

_HINT_LABEL_MAX = 60  # truncate labels in proximity hints


def _ref(node: Node, cfg: Config) -> str:
    if cfg.ids_only:
        return node.id
    short = node.id[: cfg.id_short_len]
    return f'"{node.label}" [{short}]'


def _ref_short(node: Node, cfg: Config) -> str:
    """Like ``_ref`` but truncates long labels for use in hints."""
    if cfg.ids_only:
        return node.id
    short = node.id[: cfg.id_short_len]
    label = node.label
    if len(label) > _HINT_LABEL_MAX:
        label = label[:_HINT_LABEL_MAX - 1] + "…"
    return f'"{label}" [{short}]'


def _ref_by_id(nid: str | None, nodes: dict[str, Node], cfg: Config) -> str:
    if nid is None:
        return "?"
    node = nodes.get(nid)
    return _ref(node, cfg) if node else nid


# ═══════════════════════════════════════════════════════════════════════════
# Annotation detection heuristic
# ═══════════════════════════════════════════════════════════════════════════

def _split_annotations(
    roots: list[str],
    comp_edges: list["Edge"],
    info: "CompInfo",
    children_of: dict[str, dict[str, list["Edge"]]],
    nodes: dict[str, "Node"],
    cfg: "Config",
) -> tuple[list[str], list[str]]:
    """Separate root nodes into real entry-points and annotations.

    A root is likely an *annotation* (not a true entry point) when:

    * it is a **text** element (not a shape),
    * **all** its outgoing edges use a distinctive (non-black) colour,
    * **all** its targets are already reachable via other incoming edges
      (i.e. they are not exclusively fed by this root).

    Gated by ``cfg.annotation_detection`` — when disabled every root is
    treated as a real entry point.

    Returns ``(real_roots, annotation_roots)``.
    """
    if not cfg.annotation_detection:
        return list(roots), []

    has_incoming: set[str] = set()
    for e in comp_edges:
        if e.source_id != e.target_id and e.id not in info.back_edge_ids:
            has_incoming.add(e.target_id)

    def _is_annotation(nid: str) -> bool:
        node = nodes.get(nid)
        if not node:
            return False
        if node.raw.get("type") != "text":
            return False
        kids = children_of.get(nid, {})
        if not kids:
            return False
        if not all(cid in has_incoming for cid in kids):
            return False
        for cid, edges in kids.items():
            for e in edges:
                sc = _colour_name(e.raw.get("strokeColor"))
                if sc is None or sc == "black":
                    return False
        return True

    real: list[str] = []
    annot: list[str] = []
    for r in roots:
        (annot if _is_annotation(r) else real).append(r)
    return real, annot


# ═══════════════════════════════════════════════════════════════════════════
# Component flow rendering
# ═══════════════════════════════════════════════════════════════════════════

def _render_component(
    comp: set[str],
    comp_edges: list[Edge],
    info: CompInfo,
    nodes: dict[str, Node],
    cfg: Config,
) -> list[str]:
    lines: list[str] = []

    # ── adjacency (excluding self-loops and back-edges) ──────────
    children_of: dict[str, dict[str, list[Edge]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for e in comp_edges:
        if e.source_id == e.target_id:
            continue
        if e.id in info.back_edge_ids:
            continue
        children_of[e.source_id][e.target_id].append(e)

    # self-loop & back-edge lookup
    self_loops: dict[str, list[Edge]] = defaultdict(list)
    for e in info.self_loops:
        self_loops[e.source_id].append(e)

    back_edges_from: dict[str, list[Edge]] = defaultdict(list)
    for e in comp_edges:
        if e.id in info.back_edge_ids:
            back_edges_from[e.source_id].append(e)

    # ── DFS tree ─────────────────────────────────────────────────
    shown: set[str] = set()

    def visit(nid: str, depth: int, incoming: Edge | None = None) -> None:
        node = nodes.get(nid)
        if node is None:
            return

        indent = "  " * depth
        arrow = "→ " if depth > 0 else ""
        emeta = _edge_meta(incoming) if incoming else ""

        if nid in shown:
            lines.append(f"{indent}{arrow}{_ref(node, cfg)} (see above){emeta}")
            return

        shown.add(nid)
        lines.append(f"{indent}{arrow}{_ref(node, cfg)} {_node_style(node.raw)}{emeta}")

        # self-loops
        for sl in self_loops.get(nid, []):
            lines.append(f"{indent}  ↻ self{_edge_meta(sl)}")

        # back-edges (cycles)
        for be in back_edges_from.get(nid, []):
            tgt = _ref_by_id(be.target_id, nodes, cfg)
            lines.append(
                f"{indent}  → {tgt} (back to earlier node, "
                f"forming cycle){_edge_meta(be)}"
            )

        # children
        kids = children_of.get(nid, {})
        for child_id in _sort_spatial(kids.keys(), nodes):
            child_edges = kids[child_id]
            visit(child_id, depth + 1, incoming=child_edges[0])
            for extra in child_edges[1:]:
                cref = _ref_by_id(child_id, nodes, cfg)
                lines.append(
                    f"{indent}  → {cref} (additional connection)"
                    f"{_edge_meta(extra)}"
                )

    # ── entry points ─────────────────────────────────────────────
    roots = _sort_spatial(info.roots, nodes) if info.roots else []
    if not roots:
        # cyclic with no natural root — pick spatially first
        roots = [_sort_spatial(list(comp), nodes)[0]]

    # ── classify roots into entry points vs annotations ────────
    real_roots, annotation_roots = _split_annotations(
        roots, comp_edges, info, children_of, nodes, cfg,
    )

    # Show real entry points first
    show_roots = real_roots or roots  # fall back to all if every root is annotation
    multi = len(show_roots) > 1
    for ri, root in enumerate(show_roots):
        if root in shown:
            continue
        if multi:
            if ri > 0:
                lines.append("")
            lines.append(f"Entry point {ri + 1}:")
        visit(root, 0)

    # Show annotation roots separately
    if annotation_roots and real_roots:
        lines.append("")
        lines.append(
            "Annotation"
            + ("s:" if len(annotation_roots) > 1 else ":")
        )
        for ar in annotation_roots:
            if ar not in shown:
                visit(ar, 0)

    # safety: any un-shown nodes (shouldn't happen, but be safe)
    for nid in _sort_spatial(list(comp), nodes):
        if nid not in shown:
            visit(nid, 0)

    return lines


# ═══════════════════════════════════════════════════════════════════════════
# Component header
# ═══════════════════════════════════════════════════════════════════════════

def _component_header(
    name: str, info: CompInfo, total_components: int,
) -> str:
    parts: list[str] = [info.topology]

    if info.topology == "linear":
        parts.append(f"{info.n_nodes} steps")
    else:
        parts.append(f"{info.n_nodes} nodes")

    nr = len(info.roots)
    ns = len(info.sinks)
    if info.topology != "linear":
        if nr:
            parts.append(f"{nr} {'entry' if nr == 1 else 'entries'}")
        if ns:
            parts.append(f"{ns} {'exit' if ns == 1 else 'exits'}")

    if info.self_loops:
        parts.append(f"{len(info.self_loops)} self-loop"
                      + ("s" if len(info.self_loops) != 1 else ""))
    if info.back_edge_ids:
        n = len(info.back_edge_ids)
        parts.append(f"{n} cycle{'s' if n != 1 else ''}")

    summary = ", ".join(parts)
    if total_components == 1:
        return f"### Flow ({summary})"
    return f"### {name} ({summary})"


# ═══════════════════════════════════════════════════════════════════════════
# Proximity hints for standalone elements
# ═══════════════════════════════════════════════════════════════════════════

_HINT_COUNT = 3  # show up to N nearest connected nodes


def _proximity_hints(
    node: Node,
    connected_nodes: list[Node],
    cfg: Config,
) -> list[str]:
    px, py = _center(node.raw)
    dists = []
    for cn in connected_nodes:
        cx, cy = _center(cn.raw)
        d = math.hypot(px - cx, py - cy)
        dists.append((d, cn))
    dists.sort(key=lambda t: t[0])

    hints: list[str] = []
    for _, cn in dists[:_HINT_COUNT]:
        hints.append(_ref_short(cn, cfg))
    return hints


# ═══════════════════════════════════════════════════════════════════════════
# Top-level scene formatter
# ═══════════════════════════════════════════════════════════════════════════

def format_scene(scene: dict | list, cfg: Config | None = None) -> str:
    if cfg is None:
        cfg = Config()

    raw_elements = scene if isinstance(scene, list) else scene.get("elements", [])
    nodes, edges, unresolved_arrows = _build_graph(raw_elements, cfg)

    if not nodes:
        return "The canvas is empty."

    # Split edges
    full = [e for e in edges if e.source_id and e.target_id]
    partial = [e for e in edges
               if (e.source_id or e.target_id)
               and not (e.source_id and e.target_id)]

    components, unconnected = _find_components(set(nodes), full)
    # Largest-first, then by spatial position of topmost node
    components.sort(key=lambda c: (
        -len(c),
        min(_spatial_key(n, nodes) for n in c),
    ))

    lines: list[str] = []

    # ── group detection (gated by cfg.group_detection) ─────────
    group_edges: list[GroupEdge] = []
    comp_bboxes: list[Bbox] = []
    if cfg.group_detection:
        all_raw_arrows = [
            el for el in (scene if isinstance(scene, list)
                          else scene.get("elements", []))
            if el.get("type") == "arrow" and not el.get("isDeleted", False)
        ]
        group_edges, comp_bboxes, partial = _detect_group_connections(
            components, nodes, unresolved_arrows, partial, unconnected,
            all_raw_arrows, cfg,
        )

    # ── group labels (gated by cfg.group_labels) ─────────────────
    unconnected_mut = set(unconnected)  # mutable copy
    group_labels: dict[int, str] = {}
    if cfg.group_labels and comp_bboxes:
        group_labels = _match_group_labels(
            unconnected_mut, nodes, comp_bboxes, cfg,
        )

    has_groups = bool(group_edges) or bool(group_labels)
    group_word = "group" if has_groups else "component"

    # ── reorder components by group topology ─────────────────────
    if group_edges:
        # Build a mini-graph of component indices and topo-sort it
        n_comp = len(components)
        comp_in_deg = [0] * n_comp
        comp_adj: dict[int, list[int]] = defaultdict(list)
        in_group_graph: set[int] = set()
        for ge in group_edges:
            if ge.source_idx is not None and ge.target_idx is not None:
                comp_adj[ge.source_idx].append(ge.target_idx)
                comp_in_deg[ge.target_idx] += 1
                in_group_graph.update((ge.source_idx, ge.target_idx))

        # Kahn's on group graph
        queue = sorted(i for i in in_group_graph if comp_in_deg[i] == 0)
        group_order: list[int] = []
        while queue:
            ci = queue.pop(0)
            group_order.append(ci)
            for nb in comp_adj[ci]:
                comp_in_deg[nb] -= 1
                if comp_in_deg[nb] == 0:
                    queue.append(nb)
            queue.sort()

        # Add any in-group-graph nodes not yet visited (cycles)
        for ci in sorted(in_group_graph):
            if ci not in group_order:
                group_order.append(ci)

        # Components not in group graph: append by original order
        rest = [i for i in range(n_comp) if i not in in_group_graph]
        comp_order = group_order + rest
    else:
        comp_order = list(range(len(components)))

    # ── header ───────────────────────────────────────────────────
    hparts: list[str] = []
    nc = len(components)
    nu = len(unconnected_mut)
    if nc:
        hparts.append(f"{nc} {group_word}{'s' if nc != 1 else ''}")
        if has_groups:
            names = [_group_name(i, group_labels) for i in comp_order]
            hparts[-1] += f" ({', '.join(names)})"
    if nu:
        hparts.append(f"{nu} standalone element{'s' if nu != 1 else ''}")
    if not hparts:
        hparts.append("no connections found")
    lines.append(f"## Scene: {', '.join(hparts)}")
    lines.append("")

    # ── group connections overview ───────────────────────────────
    if group_edges:
        # Sort by source component order, then target component order
        order_rank = {ci: rank for rank, ci in enumerate(comp_order)}
        group_edges.sort(key=lambda ge: (
            order_rank.get(ge.source_idx, 999),
            order_rank.get(ge.target_idx, 999),
        ))
        # Deduplicate identical src→tgt pairs, noting count
        seen_pairs: dict[tuple[int | None, int | None], list[GroupEdge]] = {}
        for ge in group_edges:
            key = (ge.source_idx, ge.target_idx)
            seen_pairs.setdefault(key, []).append(ge)

        lines.append("### Group connections")
        lines.append("")
        for (si, ti), ges in seen_pairs.items():
            s = _group_name(si, group_labels) if si is not None else "?"
            t = _group_name(ti, group_labels) if ti is not None else "?"
            meta = _group_edge_meta(ges[0].raw)
            count = f"  (×{len(ges)})" if len(ges) > 1 else ""
            lines.append(f"  {s} → {t}{meta}{count}")
        lines.append("")

    # ── components ───────────────────────────────────────────────
    for i in comp_order:
        comp = components[i]
        comp_edges = [e for e in full
                      if e.source_id in comp and e.target_id in comp]
        info = _classify(comp, comp_edges)

        gn = _group_name(i, group_labels, default_prefix="Component")
        lines.append(_component_header(gn, info, nc))
        lines.append("")
        lines.extend(_render_component(comp, comp_edges, info, nodes, cfg))
        lines.append("")

    # ── standalone elements ──────────────────────────────────────
    if unconnected_mut:
        connected_nodes = [nodes[n] for n in nodes if n not in unconnected_mut]
        lines.append("### Standalone elements")
        lines.append("")
        for nid in _sort_spatial(unconnected_mut, nodes):
            node = nodes.get(nid)
            if not node:
                continue
            line = f"{_ref(node, cfg)} {_node_style(node.raw)}"
            # When groups are detected, show which group this is nearest to
            if has_groups and comp_bboxes:
                px, py = _center(node.raw)
                gi = _find_comp_at(px, py, comp_bboxes, cfg.group_threshold)
                if gi is not None:
                    gn = _group_name(gi, group_labels)
                    line += f"  (near group {gn})"
            lines.append(line)
            if connected_nodes:
                hints = _proximity_hints(node, connected_nodes, cfg)
                for h in hints:
                    lines.append(f"  near: {h}")
        lines.append("")

    # ── partial connections ──────────────────────────────────────
    if partial:
        lines.append("### Partial connections (one end unresolved)")
        lines.append("")
        for e in partial:
            s = _ref_by_id(e.source_id, nodes, cfg)
            t = _ref_by_id(e.target_id, nodes, cfg)
            lines.append(f"  {s} → {t}{_edge_meta(e)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ed2text",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""binding modes (for -m/--binding-mode, requires proximity):
  auto        (default) Cross-check explicit bindings against proximity;
              prefer more specific nearby elements over wrong bindings.
  fallback    Trust explicit bindings; use proximity only when missing.
  proximity   Ignore all explicit bindings; resolve by geometry only.
  strict      Only use explicit bindings (same as --no-proximity).

examples:
  %(prog)s diagram.excalidraw
  %(prog)s --no-heuristics diagram.excalidraw
  %(prog)s --no-proximity --no-annotations diagram.excalidraw
  %(prog)s -m fallback -t 80 diagram.excalidraw
  cat scene.json | %(prog)s
""",
    )

    p.add_argument(
        "file", nargs="?", default="-",
        help='Path to .excalidraw JSON file ("-" or omit for stdin).',
    )

    disp = p.add_argument_group("display")
    disp.add_argument(
        "-I", "--ids-only", action="store_true", default=False,
        help="Show raw IDs instead of human-readable labels.",
    )
    disp.add_argument(
        "--id-short-len", type=int, default=8, metavar="N",
        help="Characters of element ID shown in [brackets].  (default: 8)",
    )

    # ── Proximity ────────────────────────────────────────────────
    prox = p.add_argument_group(
        "proximity — guess arrow endpoints from geometry when explicit "
        "bindings are missing or wrong"
    )
    prox.add_argument(
        "--no-proximity", action="store_true", default=False,
        help="Disable.  Only trust explicit Excalidraw bindings; unbound "
        "arrow endpoints show as \"?\".  (equivalent to -m strict)",
    )
    prox.add_argument(
        "-m", "--binding-mode", choices=BINDING_MODES, default="auto",
        metavar="MODE",
        help="Strategy for combining proximity with explicit bindings.  "
        "(default: auto; see epilog for details)",
    )
    prox.add_argument(
        "-t", "--proximity-threshold", type=float, default=50, metavar="PX",
        help="Max bbox distance (px) to consider an element as a candidate.  "
        "(default: 50)",
    )
    prox.add_argument(
        "-a", "--ambiguity-tolerance", type=float, default=30, metavar="PX",
        help="Centre-distance gap (px) within which candidates are "
        "considered ambiguous.  (default: 30)",
    )

    # ── Visual containment ───────────────────────────────────────
    vc = p.add_argument_group(
        "visual containment — infer shape labels from text elements "
        "placed inside them without a formal Excalidraw binding"
    )
    vc.add_argument(
        "--no-visual-containment", action="store_true", default=False,
        help="Disable.  Shapes without bound text keep a generic "
        "\"rectangle\" / \"ellipse\" label.",
    )

    # ── Group detection ──────────────────────────────────────────
    grp = p.add_argument_group(
        "group detection — resolve long unbound arrows as connections "
        "between component clusters rather than individual elements"
    )
    grp.add_argument(
        "--no-groups", action="store_true", default=False,
        help="Disable.  Inter-group arrows will not be detected.",
    )
    grp.add_argument(
        "-g", "--group-threshold", type=float,
        default=DEFAULT_GROUP_THRESHOLD, metavar="PX",
        help="Max distance (px) from an arrow tip to a component bounding "
        f"box.  (default: {DEFAULT_GROUP_THRESHOLD})",
    )

    # ── Group labels ─────────────────────────────────────────────
    gl = p.add_argument_group(
        "group labels — match large standalone text (like section titles) "
        "to the nearest component and use it as the group name"
    )
    gl.add_argument(
        "--no-group-labels", action="store_true", default=False,
        help="Disable.  Components are named \"Component N\" instead.",
    )
    gl.add_argument(
        "--group-label-min-size", type=float,
        default=DEFAULT_GROUP_LABEL_MIN_SIZE, metavar="PX",
        help="Min fontSize (px) for text to qualify as a group label.  "
        f"(default: {DEFAULT_GROUP_LABEL_MIN_SIZE})",
    )

    # ── Annotation detection ─────────────────────────────────────
    ann = p.add_argument_group(
        "annotations — separate commentary text (coloured arrows into "
        "existing flow) from real entry points"
    )
    ann.add_argument(
        "--no-annotations", action="store_true", default=False,
        help="Disable.  All root nodes are shown as entry points.",
    )

    # ── Master switch ────────────────────────────────────────────
    p.add_argument(
        "--no-heuristics", action="store_true", default=False,
        help="Turn off ALL heuristics at once.",
    )

    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    all_off = args.no_heuristics
    cfg = Config(
        binding_mode=args.binding_mode,
        proximity_threshold=args.proximity_threshold,
        ambiguity_tolerance=args.ambiguity_tolerance,
        ids_only=args.ids_only,
        id_short_len=args.id_short_len,
        group_threshold=args.group_threshold,
        group_label_min_size=args.group_label_min_size,
        proximity=not (all_off or args.no_proximity),
        visual_containment=not (all_off or args.no_visual_containment),
        group_detection=not (all_off or args.no_groups),
        group_labels=not (all_off or args.no_group_labels),
        annotation_detection=not (all_off or args.no_annotations),
    )
    if args.file == "-":
        data = json.load(sys.stdin)
    else:
        with open(args.file) as f:
            data = json.load(f)
    print(format_scene(data, cfg), end="")


if __name__ == "__main__":
    main()
