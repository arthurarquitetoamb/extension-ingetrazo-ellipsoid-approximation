"""Ellipsoid Approximation — IngeTrazo plugin.

Builds symmetric ellipsoid-like solids from selected faces or groups using
parallel edge offset (like Progressive Extrusion) instead of centroid scaling.
Supports multiple disconnected islands, faces with holes, nested islands, and
multi-closure tops where each arm or split island closes cleanly at its own
offset reduction ridge or collapse point.
"""
from __future__ import annotations

import copy
import math
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtGui import QVector3D
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

try:
    from core.group import Group, iter_placements
    from core.history import SnapshotImport
    from core.mesh import Face, Mesh
    CORE_OK = True
    CORE_ERROR: Optional[BaseException] = None
except ImportError as exc:
    CORE_OK = False
    CORE_ERROR = exc

try:
    from core.solids import (
        SUBTRACT as _SUBTRACT,
        SolidError as _SolidError,
        SolidOperationCommand as _SolidOperationCommand,
    )
    SOLIDS_OK = True
    SOLIDS_ERROR: Optional[BaseException] = None
except ImportError as exc:
    SOLIDS_OK = False
    SOLIDS_ERROR = exc


PLUGIN_NAME = "Ellipsoid Approximation"
EPSILON = 1e-9
POINT_DIGITS = 6

Point2 = Tuple[float, float]


@dataclass
class _FaceData:
    outer: List[QVector3D]
    holes: List[List[QVector3D]]
    attrs: dict
    normal: QVector3D


@dataclass
class _BoundaryEdge:
    face_index: int
    start: QVector3D
    end: QVector3D


@dataclass
class _OffsetRegion:
    origin: QVector3D
    axis_u: QVector3D
    axis_v: QVector3D
    loops: List[List[Point2]]
    attrs: dict


def _unit(vector: QVector3D) -> Optional[QVector3D]:
    length = float(vector.length())
    if length <= EPSILON:
        return None
    return QVector3D(vector) / length


def _newell(points: Sequence[QVector3D]) -> QVector3D:
    x = y = z = 0.0
    for index, point in enumerate(points):
        following = points[(index + 1) % len(points)]
        x += (point.y() - following.y()) * (point.z() + following.z())
        y += (point.z() - following.z()) * (point.x() + following.x())
        z += (point.x() - following.x()) * (point.y() + following.y())
    return QVector3D(x, y, z)


def _point_key(point: QVector3D) -> Tuple[float, float, float]:
    return (
        round(float(point.x()), POINT_DIGITS),
        round(float(point.y()), POINT_DIGITS),
        round(float(point.z()), POINT_DIGITS),
    )


def _edge_key(start: QVector3D, end: QVector3D):
    first, second = _point_key(start), _point_key(end)
    return (first, second) if first <= second else (second, first)


def _map_point(point, matrix) -> QVector3D:
    mapped = matrix.map(point) if matrix is not None else point
    return QVector3D(float(mapped.x()), float(mapped.y()), float(mapped.z()))


def _face_data(face, matrix=None) -> Optional[_FaceData]:
    if getattr(face, "interior", False):
        return None
    outer = [
        _map_point(point, matrix)
        for point in (getattr(face, "vertices", ()) or ())
    ]
    if len(outer) < 3:
        return None
    normal = _unit(_newell(outer))
    if normal is None:
        return None
    holes: List[List[QVector3D]] = []
    for loop in getattr(face, "holes", ()) or ():
        points = [_map_point(point, matrix) for point in loop]
        if len(points) >= 3 and _unit(_newell(points)) is not None:
            holes.append(points)
    attrs = copy.deepcopy(dict(getattr(face, "attrs", {}) or {}))
    return _FaceData(outer, holes, attrs, normal)


def _face_key(face: _FaceData):
    return tuple(sorted(_point_key(point) for point in face.outer))


def _face_matrices(scene) -> Dict[int, object]:
    """World matrix of every face object placed in the scene."""
    matrices: Dict[int, object] = {}
    for top in getattr(scene, "groups", ()) or ():
        for placement, matrix in iter_placements(top):
            if matrix is None:
                continue
            mesh = getattr(placement, "mesh", None)
            for face in getattr(mesh, "faces", ()) or ():
                matrices.setdefault(id(face), matrix)
    return matrices


def _collect_selection(scene, exclude_groups=()) -> List[_FaceData]:
    faces: List[_FaceData] = []
    seen_faces = set()
    excluded = set(exclude_groups)
    matrices = _face_matrices(scene)

    def add_face(face, matrix=None):
        data = _face_data(face, matrix)
        if data is None:
            return
        key = _face_key(data)
        if key not in seen_faces:
            seen_faces.add(key)
            faces.append(data)

    for item in list(getattr(scene, "selection", None) or ()):
        if isinstance(item, Face):
            add_face(item, matrices.get(id(item)))
        elif isinstance(item, Group) and item not in excluded:
            for placement, matrix in iter_placements(item):
                mesh = getattr(placement, "mesh", None)
                for face in getattr(mesh, "faces", ()) or ():
                    add_face(face, matrix)
    return faces


def _selected_target(scene) -> Optional[Group]:
    """The body group the Boolean subtract cuts, when the selection says so."""
    items = list(getattr(scene, "selection", None) or ())
    selected_faces = [item for item in items if isinstance(item, Face)]
    groups = []
    for item in items:
        if isinstance(item, Group) and item not in groups:
            groups.append(item)
    if not selected_faces or not groups:
        return None
    if len(groups) > 1:
        raise ValueError(
            "Select exactly one body group to subtract from, next to the "
            "profile face(s).")
    return groups[0]


def _stretch_center(faces: Sequence[_FaceData]) -> QVector3D:
    """Bounding-box midpoint used only when stretching a Boolean cutter."""
    xs = [p.x() for face in faces for p in face.outer]
    ys = [p.y() for face in faces for p in face.outer]
    zs = [p.z() for face in faces for p in face.outer]
    if not xs:
        raise ValueError("The selection contains no usable face vertices.")
    return QVector3D(
        (min(xs) + max(xs)) * 0.5,
        (min(ys) + max(ys)) * 0.5,
        (min(zs) + max(zs)) * 0.5,
    )


def _stretch_mesh(mesh: Mesh, centre: QVector3D,
                  factors: Sequence[float]) -> Mesh:
    """Scale every vertex of ``mesh`` about ``centre``, per world axis."""
    sx, sy, sz = (float(value) for value in factors)
    if abs(sx - 1.0) <= EPSILON and abs(sy - 1.0) <= EPSILON \
            and abs(sz - 1.0) <= EPSILON:
        return mesh
    cx, cy, cz = float(centre.x()), float(centre.y()), float(centre.z())
    for vertex in list(getattr(mesh, "vertices", ()) or ()):
        point = vertex.position
        mesh.move_vertex(vertex, QVector3D(
            cx + (float(point.x()) - cx) * sx - float(point.x()),
            cy + (float(point.y()) - cy) * sy - float(point.y()),
            cz + (float(point.z()) - cz) * sz - float(point.z()),
        ))
    return mesh


def _boundary_edges(faces: Sequence[_FaceData],
                    oriented_faces) -> List[_BoundaryEdge]:
    incidents: Dict[tuple, list] = {}
    for face_index, (outer, holes) in enumerate(oriented_faces):
        for loop in [outer] + holes:
            for index, start in enumerate(loop):
                end = loop[(index + 1) % len(loop)]
                incidents.setdefault(_edge_key(start, end), []).append(
                    (face_index, start, end))

    boundary = []
    for entries in incidents.values():
        if len(entries) == 1:
            boundary.append(_BoundaryEdge(*entries[0]))
            continue
        normals = [faces[entry[0]].normal for entry in entries]
        coplanar = all(
            abs(float(QVector3D.dotProduct(normals[0], normal))) > 0.99999
            for normal in normals[1:]
        )
        if not coplanar:
            boundary.extend(_BoundaryEdge(*entry) for entry in entries)
    return boundary


def _oriented_face_loops(faces: Sequence[_FaceData], normal: QVector3D):
    oriented = []
    for face in faces:
        outer = list(face.outer)
        holes = [list(loop) for loop in face.holes]
        if float(QVector3D.dotProduct(_newell(outer), normal)) < 0.0:
            outer.reverse()
            holes = [list(reversed(loop)) for loop in holes]
        oriented.append((outer, holes))
    return oriented


def _add_mesh_face(mesh, points, attrs=None, holes=None):
    if holes:
        face = mesh.add_face(points, holes)
    else:
        face = mesh.add_face(points)
    if attrs:
        face.attrs.update(copy.deepcopy(attrs))
    return face


def _add_wall(mesh, points, attrs):
    clean = []
    for point in points:
        if not clean or (point - clean[-1]).length() > EPSILON:
            clean.append(point)
    if len(clean) > 1 and (clean[0] - clean[-1]).length() <= EPSILON:
        clean.pop()
    if len(clean) == 4:
        if (clean[0] - clean[2]).length() <= EPSILON:
            clean = clean[1:]
        elif (clean[1] - clean[3]).length() <= EPSILON:
            clean = [clean[0], clean[1], clean[3]]
    if len(clean) < 3:
        return
    if len(clean) == 3:
        if _unit(_newell(clean)) is not None:
            _add_mesh_face(mesh, clean, attrs)
        return

    normal = _unit(_newell(clean))
    if normal is None:
        return
    extent = max(
        (clean[index] - clean[(index + 1) % len(clean)]).length()
        for index in range(len(clean))
    )
    tolerance = max(1e-8, extent * 1e-6)
    planar = all(
        abs(float(QVector3D.dotProduct(point - clean[0], normal))) <= tolerance
        for point in clean[1:]
    )
    if planar:
        _add_mesh_face(mesh, clean, attrs)
        return

    # Fan-triangulate non-planar polygons (quads or merged ridge walls).
    anchor = clean[0]
    for index in range(1, len(clean) - 1):
        triangle = [anchor, clean[index], clean[index + 1]]
        if _unit(_newell(triangle)) is not None:
            _add_mesh_face(mesh, triangle, attrs)


def _dominant_normal(faces: Sequence[_FaceData]) -> QVector3D:
    reference = faces[0].normal
    total = QVector3D()
    for face in faces:
        face_normal = face.normal
        if float(QVector3D.dotProduct(face_normal, reference)) < 0.0:
            face_normal = -face_normal
        total += face_normal
    normal = _unit(total)
    if normal is None:
        raise ValueError("The selected faces do not have a usable normal.")
    return normal


# ---------------------------------------------------------------------------
# Edge-offset engine (adapted from Progressive Extrusion)
#
# Shifts every boundary edge parallel to itself by the same signed distance
# (negative insets) and builds the arrangement of shifted lines.  This
# naturally supports holes, disconnected islands, nested islands, corridor
# splits into new islands, and straight-skeleton ridge/point multi-closures
# where each arm or island finishes at its own collapse offset.
# ---------------------------------------------------------------------------

def _sub2(a: Point2, b: Point2) -> Point2:
    return (a[0] - b[0], a[1] - b[1])


def _cross2(a: Point2, b: Point2) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _dot2(a: Point2, b: Point2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _area2(points: Sequence[Point2]) -> float:
    total = 0.0
    for index, point in enumerate(points):
        following = points[(index + 1) % len(points)]
        total += point[0] * following[1] - following[0] * point[1]
    return total / 2.0


def _clean_loop2(points: Sequence[Point2]) -> List[Point2]:
    clean: List[Point2] = []
    for point in points:
        point = (float(point[0]), float(point[1]))
        if not clean or math.hypot(point[0] - clean[-1][0],
                                   point[1] - clean[-1][1]) > 1e-12:
            clean.append(point)
    if len(clean) > 1 and math.hypot(clean[0][0] - clean[-1][0],
                                     clean[0][1] - clean[-1][1]) <= 1e-12:
        clean.pop()
    return clean


def _loop_bbox(loop: Sequence[Point2]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in loop]
    ys = [p[1] for p in loop]
    return (min(xs), min(ys), max(xs), max(ys))


def _point_on_segment2(point: Point2, a: Point2, b: Point2,
                       tolerance: float = 1e-9) -> bool:
    px, py = point[0], point[1]
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    ex, ey = bx - ax, by - ay
    length_sq = ex * ex + ey * ey
    if length_sq <= EPSILON * EPSILON:
        dx, dy = px - ax, py - ay
        return dx * dx + dy * dy <= tolerance * tolerance
    # Fast bbox reject
    if (px < (ax if ax < bx else bx) - tolerance
            or px > (ax if ax > bx else bx) + tolerance
            or py < (ay if ay < by else by) - tolerance
            or py > (ay if ay > by else by) + tolerance):
        return False
    dpx, dpy = px - ax, py - ay
    cross = ex * dpy - ey * dpx
    if cross * cross > tolerance * tolerance * length_sq:
        return False
    along = dpx * ex + dpy * ey
    tol_len = tolerance * math.sqrt(length_sq)
    return -tol_len <= along <= length_sq + tol_len


def _point_in_polygon2(point: Point2, polygon: Sequence[Point2],
                       bbox: Optional[Tuple[float, float, float, float]] = None) -> bool:
    px, py = point[0], point[1]
    if bbox is not None:
        if (px < bbox[0] - 1e-9 or px > bbox[2] + 1e-9
                or py < bbox[1] - 1e-9 or py > bbox[3] + 1e-9):
            return False
    inside = False
    n = len(polygon)
    ax, ay = polygon[n - 1]
    for i in range(n):
        bx, by = polygon[i]
        # Inline point-on-segment check
        ex, ey = bx - ax, by - ay
        minx = ax if ax < bx else bx
        maxx = ax if ax > bx else bx
        miny = ay if ay < by else by
        maxy = ay if ay > by else by
        if minx - 1e-9 <= px <= maxx + 1e-9 and miny - 1e-9 <= py <= maxy + 1e-9:
            length_sq = ex * ex + ey * ey
            if length_sq <= 1e-18:
                dx, dy = px - ax, py - ay
                if dx * dx + dy * dy <= 1e-18:
                    return True
            else:
                dpx, dpy = px - ax, py - ay
                cross = ex * dpy - ey * dpx
                if cross * cross <= 1e-18 * length_sq:
                    along = dpx * ex + dpy * ey
                    tol_len = 1e-9 * math.sqrt(length_sq)
                    if -tol_len <= along <= length_sq + tol_len:
                        return True
        if (ay > py) != (by > py):
            crossing_x = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < crossing_x:
                inside = not inside
        ax, ay = bx, by
    return inside


def _probe_point(loop: Sequence[Point2], other: Sequence[Point2]) -> Point2:
    for edge_index, a in enumerate(loop):
        b = loop[(edge_index + 1) % len(loop)]
        midpoint = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        if not any(_point_on_segment2(midpoint, other[j],
                                      other[(j + 1) % len(other)])
                   for j in range(len(other))):
            return midpoint
    return loop[0]


def _loop_depths(loops: Sequence[Sequence[Point2]]) -> List[int]:
    depths = []
    for index, loop in enumerate(loops):
        depth = 0
        for other_index, other in enumerate(loops):
            if other_index == index:
                continue
            probe = _probe_point(loop, other)
            if _point_in_polygon2(probe, other):
                depth += 1
        depths.append(depth)
    return depths


def _region_contains(point: Point2, loops, depths) -> bool:
    inside_outer = False
    for loop, depth in zip(loops, depths):
        if _point_in_polygon2(point, loop):
            if depth % 2 == 1:
                return False
            inside_outer = True
    return inside_outer


def _distance_point_segment2(point: Point2, a: Point2, b: Point2) -> float:
    edge = _sub2(b, a)
    length_squared = _dot2(edge, edge)
    if length_squared <= EPSILON:
        return math.hypot(point[0] - a[0], point[1] - a[1])
    fraction = max(0.0, min(1.0, _dot2(_sub2(point, a), edge) / length_squared))
    closest = (a[0] + edge[0] * fraction, a[1] + edge[1] * fraction)
    return math.hypot(point[0] - closest[0], point[1] - closest[1])


def _region_cache_data(loops, depths):
    bboxes = [_loop_bbox(loop) for loop in loops]
    edges_per_loop = []
    for loop in loops:
        n = len(loop)
        edges = []
        ax, ay = loop[n - 1]
        for i in range(n):
            bx, by = loop[i]
            ex, ey = bx - ax, by - ay
            lsq = ex * ex + ey * ey
            edges.append((ax, ay, ex, ey, lsq))
            ax, ay = bx, by
        edges_per_loop.append(edges)
    return (loops, depths, bboxes, edges_per_loop)


def _signed_distance_fast(point: Point2, region_data) -> float:
    loops, depths, bboxes, edges_per_loop = region_data
    px, py = point[0], point[1]
    best_sq = float("inf")
    for bbox, edges in zip(bboxes, edges_per_loop):
        # Lower bound squared distance from point to loop bbox
        dx_box = 0.0
        if px < bbox[0]:
            dx_box = bbox[0] - px
        elif px > bbox[2]:
            dx_box = px - bbox[2]
        dy_box = 0.0
        if py < bbox[1]:
            dy_box = bbox[1] - py
        elif py > bbox[3]:
            dy_box = py - bbox[3]
        if dx_box * dx_box + dy_box * dy_box >= best_sq:
            continue
        for ax, ay, ex, ey, lsq in edges:
            dpx, dpy = px - ax, py - ay
            if lsq <= EPSILON:
                dsq = dpx * dpx + dpy * dpy
            else:
                t = (dpx * ex + dpy * ey) / lsq
                if t <= 0.0:
                    dsq = dpx * dpx + dpy * dpy
                elif t >= 1.0:
                    qx, qy = dpx - ex, dpy - ey
                    dsq = qx * qx + qy * qy
                else:
                    qx, qy = dpx - ex * t, dpy - ey * t
                    dsq = qx * qx + qy * qy
            if dsq < best_sq:
                best_sq = dsq
    distance = math.sqrt(best_sq)
    inside_outer = False
    for loop, depth, bbox in zip(loops, depths, bboxes):
        if _point_in_polygon2(point, loop, bbox):
            if depth % 2 == 1:
                return distance
            inside_outer = True
    return -distance if inside_outer else distance


def _signed_distance_region(point: Point2, loops, depths) -> float:
    return _signed_distance_fast(point, _region_cache_data(loops, depths))


def _prepare_loops(loops):
    prepared = []
    for loop in loops:
        clean = _clean_loop2(loop)
        if len(clean) >= 3 and abs(_area2(clean)) > EPSILON:
            prepared.append(clean)
    depths = _loop_depths(prepared)
    oriented = []
    for loop, depth in zip(prepared, depths):
        # Region on the left of every directed edge: outer loops CCW, holes CW.
        want_positive = depth % 2 == 0
        if (_area2(loop) > 0.0) != want_positive:
            loop = list(reversed(loop))
        oriented.append(loop)
    return oriented, depths


def _line_meet(first, second, corner: Point2) -> Point2:
    if first is None or second is None:
        line = second or first
        point, direction = line
        along = _dot2(_sub2(corner, point), direction)
        return (point[0] + direction[0] * along,
                point[1] + direction[1] * along)
    (p, r), (q, s) = first, second
    denominator = _cross2(r, s)
    if abs(denominator) < 1e-14:
        along = _dot2(_sub2(corner, p), r)
        return (p[0] + r[0] * along, p[1] + r[1] * along)
    fraction = _cross2(_sub2(q, p), s) / denominator
    return (p[0] + r[0] * fraction, p[1] + r[1] * fraction)


def _offset_raw_segments(loops, offset: float):
    """Shifted edge lines, one segment per original edge, mitred corners."""
    segments = []
    source_edges = []
    source = 0
    for loop in loops:
        lines = []
        for index, a in enumerate(loop):
            b = loop[(index + 1) % len(loop)]
            edge = _sub2(b, a)
            length = math.hypot(*edge)
            if length <= EPSILON:
                lines.append(None)
                continue
            # Region is on the left, so the outward normal is on the right.
            normal = (edge[1] / length, -edge[0] / length)
            shifted = (a[0] + normal[0] * offset,
                       a[1] + normal[1] * offset)
            lines.append((shifted, (edge[0] / length, edge[1] / length)))
            source_edges.append((a, b))
        for index, a in enumerate(loop):
            b = loop[(index + 1) % len(loop)]
            previous = lines[index - 1]
            current = lines[index]
            following = lines[(index + 1) % len(loop)]
            if current is None:
                continue
            start = _line_meet(previous, current, a)
            end = _line_meet(current, following, b)
            if math.hypot(end[0] - start[0], end[1] - start[1]) > 1e-12:
                segments.append((start, end, source))
            source += 1
    return segments, source_edges


def _split_parameters(a: Point2, b: Point2, c: Point2, d: Point2):
    """Parameters where segment cd meets ab, on ab and on cd."""
    r = _sub2(b, a)
    s = _sub2(d, c)
    denominator = _cross2(r, s)
    on_ab: List[float] = []
    on_cd: List[float] = []
    if abs(denominator) > 1e-14:
        t = _cross2(_sub2(c, a), s) / denominator
        u = _cross2(_sub2(c, a), r) / denominator
        if -1e-10 <= t <= 1.0 + 1e-10 and -1e-10 <= u <= 1.0 + 1e-10:
            on_ab.append(max(0.0, min(1.0, t)))
            on_cd.append(max(0.0, min(1.0, u)))
        return on_ab, on_cd
    if abs(_cross2(r, _sub2(c, a))) > 1e-10 * max(1.0, math.hypot(*r)):
        return on_ab, on_cd
    length_squared = _dot2(r, r)
    if length_squared <= EPSILON:
        return on_ab, on_cd
    for point in (c, d):
        t = _dot2(_sub2(point, a), r) / length_squared
        if -1e-10 <= t <= 1.0 + 1e-10:
            on_ab.append(max(0.0, min(1.0, t)))
    other_squared = _dot2(s, s)
    if other_squared > EPSILON:
        for point in (a, b):
            u = _dot2(_sub2(point, c), s) / other_squared
            if -1e-10 <= u <= 1.0 + 1e-10:
                on_cd.append(max(0.0, min(1.0, u)))
    return on_ab, on_cd


def _arrangement(segments):
    """Split segments at every meeting; return nodes and atomic segments."""
    n_seg = len(segments)
    seg_bboxes = []
    for a, b, _source in segments:
        ax, ay = a[0], a[1]
        bx, by = b[0], b[1]
        seg_bboxes.append((
            (ax if ax < bx else bx) - 1e-9,
            (ay if ay < by else by) - 1e-9,
            (ax if ax > bx else bx) + 1e-9,
            (ay if ay > by else by) + 1e-9,
        ))
    splits: List[List[float]] = [[0.0, 1.0] for _ in segments]
    for i in range(n_seg):
        a, b, _source = segments[i]
        b0, b1, b2, b3 = seg_bboxes[i]
        for j in range(i + 1, n_seg):
            c0, c1, c2, c3 = seg_bboxes[j]
            if b2 < c0 or c2 < b0 or b3 < c1 or c3 < b1:
                continue
            c, d, _other = segments[j]
            on_ab, on_cd = _split_parameters(a, b, c, d)
            if on_ab:
                splits[i].extend(on_ab)
            if on_cd:
                splits[j].extend(on_cd)

    nodes: List[Point2] = []

    def node_id(point: Point2) -> int:
        for index, existing in enumerate(nodes):
            if math.hypot(point[0] - existing[0],
                          point[1] - existing[1]) <= 1e-9:
                return index
        nodes.append(point)
        return len(nodes) - 1

    atomic = []
    seen = set()
    for (a, b, source), parameters in zip(segments, splits):
        ordered = sorted(parameters)
        unique = []
        for value in ordered:
            if not unique or value - unique[-1] > 1e-10:
                unique.append(value)
        for start_t, end_t in zip(unique, unique[1:]):
            start = (a[0] + (b[0] - a[0]) * start_t,
                     a[1] + (b[1] - a[1]) * start_t)
            end = (a[0] + (b[0] - a[0]) * end_t,
                   a[1] + (b[1] - a[1]) * end_t)
            if math.hypot(end[0] - start[0], end[1] - start[1]) <= 1e-12:
                continue
            u, v = node_id(start), node_id(end)
            if u == v or (min(u, v), max(u, v)) in seen:
                continue
            seen.add((min(u, v), max(u, v)))
            atomic.append((u, v, source))
    return nodes, atomic


def _face_samples(points: Sequence[Point2]) -> List[Point2]:
    """Ear centroids used as deep interior samples for face selection."""
    samples = []
    count = len(points)
    for index in range(count):
        a = points[index - 1]
        b = points[index]
        c = points[(index + 1) % count]
        if _cross2(_sub2(b, a), _sub2(c, b)) > EPSILON:
            samples.append(((a[0] + b[0] + c[0]) / 3.0,
                            (a[1] + b[1] + c[1]) / 3.0))
    return samples


def _arrangement_faces(nodes, atomic):
    """All faces of the arrangement; positive area keeps the face on the left."""
    outgoing: Dict[int, list] = {}
    for u, v, source in atomic:
        outgoing.setdefault(u, []).append((v, source))
        outgoing.setdefault(v, []).append((u, source))
    for node, entries in outgoing.items():
        entries.sort(key=lambda entry: math.atan2(
            nodes[entry[0]][1] - nodes[node][1],
            nodes[entry[0]][0] - nodes[node][0]))

    def next_edge(u: int, v: int):
        entries = outgoing[v]
        twin = next(index for index, entry in enumerate(entries)
                    if entry[0] == u)
        return entries[twin - 1][0]

    faces = []
    face_of: Dict[Tuple[int, int], int] = {}
    visited = set()
    for u, v, _source in atomic:
        for start in ((u, v), (v, u)):
            if start in visited:
                continue
            walk = [start]
            visited.add(start)
            current = start
            for _guard in range(len(atomic) * 2 + 4):
                following = (current[1], next_edge(*current))
                if following == start:
                    break
                if following in visited:
                    walk = []
                    break
                visited.add(following)
                walk.append(following)
                current = following
            if not walk or walk[-1][1] != start[0]:
                continue
            points = [nodes[edge[0]] for edge in walk]
            face_index = len(faces)
            faces.append({"edges": walk, "points": points,
                          "area": _area2(points)})
            for edge in walk:
                face_of[edge] = face_index
    return faces, face_of


def _chain_boundary(boundary, nodes):
    """Chain directed boundary segments into loops, splitting at touches."""
    outgoing: Dict[int, list] = {}
    for index, (u, _v, _source) in enumerate(boundary):
        outgoing.setdefault(u, []).append(index)
    for node, indices in outgoing.items():
        indices.sort(key=lambda index: math.atan2(
            nodes[boundary[index][1]][1] - nodes[node][1],
            nodes[boundary[index][1]][0] - nodes[node][0]))

    visited = set()
    loops = []
    for first in range(len(boundary)):
        if first in visited:
            continue
        chain = [first]
        visited.add(first)
        current = first
        while boundary[current][1] != boundary[first][0]:
            node = boundary[current][1]
            candidates = [index for index in outgoing.get(node, [])
                          if index not in visited]
            if not candidates:
                chain = []
                break
            reverse_angle = math.atan2(
                nodes[boundary[current][0]][1] - nodes[node][1],
                nodes[boundary[current][0]][0] - nodes[node][0])
            ordered = sorted(
                candidates,
                key=lambda index: math.atan2(
                    nodes[boundary[index][1]][1] - nodes[node][1],
                    nodes[boundary[index][1]][0] - nodes[node][0]))
            chosen = ordered[-1]
            for index in ordered:
                angle = math.atan2(
                    nodes[boundary[index][1]][1] - nodes[node][1],
                    nodes[boundary[index][1]][0] - nodes[node][0])
                if angle < reverse_angle - 1e-12:
                    chosen = index
            chain.append(chosen)
            visited.add(chosen)
            current = chosen
        if not chain:
            continue
        segments = [(nodes[boundary[index][0]], nodes[boundary[index][1]],
                     boundary[index][2]) for index in chain]
        points = [segment[0] for segment in segments]
        loops.append({"points": points, "segments": segments,
                      "area": _area2(points)})
    return loops


def _ridge_sources(segment, source_edges, offset, tolerance):
    """Original edges whose shifted line carries this ridge segment."""
    a, b = segment
    direction = _sub2(b, a)
    length = math.hypot(*direction)
    if length <= EPSILON:
        return []
    direction = (direction[0] / length, direction[1] / length)
    midpoint = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
    sources = []
    for source, (start, end) in enumerate(source_edges):
        edge = _sub2(end, start)
        edge_length = math.hypot(*edge)
        if edge_length <= EPSILON:
            continue
        edge_direction = (edge[0] / edge_length, edge[1] / edge_length)
        if abs(_cross2(direction, edge_direction)) > 1e-9:
            continue
        outward = (edge_direction[1], -edge_direction[0])
        if abs(_dot2(_sub2(midpoint, start), outward) - offset) > tolerance:
            continue
        reach = abs(offset) + tolerance
        along = _dot2(_sub2(midpoint, start), edge_direction)
        if -reach <= along <= edge_length + reach:
            sources.append(source)
    return sources


def _ridge_loops(nodes, atomic, boundary, region_data, source_edges,
                 offset, extent):
    """Straight-skeleton ridge segments at this offset."""
    tolerance = 1e-9 * extent
    boundary_keys = {(min(u, v), max(u, v)) for u, v, _source in boundary}
    pieces = []
    for u, v, _source in atomic:
        if (min(u, v), max(u, v)) in boundary_keys:
            continue
        a, b = nodes[u], nodes[v]
        if math.hypot(b[0] - a[0], b[1] - a[1]) <= tolerance:
            continue
        midpoint = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        if abs(_signed_distance_fast(midpoint, region_data)
               - offset) <= tolerance:
            pieces.append((a, b))
    if not pieces:
        return []

    def key(point):
        return (round(point[0], 9), round(point[1], 9))

    adjacency: Dict[tuple, list] = {}
    for index, (a, b) in enumerate(pieces):
        for point in (a, b):
            adjacency.setdefault(key(point), []).append(index)
    used = set()
    loops = []

    def walk(start_index, start_key):
        chain = []
        current = start_index
        at = start_key
        while current not in used:
            used.add(current)
            a, b = pieces[current]
            if key(a) == at:
                chain.append((a, b))
                at = key(b)
            else:
                chain.append((b, a))
                at = key(a)
            following = [index for index in adjacency.get(at, [])
                         if index not in used]
            if len(adjacency.get(at, [])) != 2 or not following:
                break
            current = following[0]
        return chain

    starts = []
    for index, (a, b) in enumerate(pieces):
        for point in (a, b):
            if len(adjacency[key(point)]) != 2:
                starts.append((index, key(point)))
    for index, start_key in starts:
        if index in used:
            continue
        chain = walk(index, start_key)
        if chain:
            loops.append(chain)
    for index in range(len(pieces)):
        if index not in used:
            chain = walk(index, key(pieces[index][0]))
            if chain:
                loops.append(chain)

    result = []
    for chain in loops:
        points = [chain[0][0]] + [segment[1] for segment in chain]
        segments = []
        for a, b in chain:
            sources = _ridge_sources((a, b), source_edges, offset,
                                     max(tolerance, 1e-6 * extent))
            if sources:
                segments.extend((a, b, source) for source in sources)
            else:
                segments.append((a, b, -1))
        result.append({"points": points, "segments": segments,
                       "area": 0.0, "ridge": True})
    return result


def _collapse_points(nodes, raw, prepared, region_data, offset, extent):
    tolerance = 1e-9 * extent
    candidates = list(nodes)
    for a, b, _source in raw:
        candidates.extend([a, b])
    lines = []
    for loop in prepared:
        for index, a in enumerate(loop):
            b = loop[(index + 1) % len(loop)]
            edge = _sub2(b, a)
            length = math.hypot(*edge)
            if length <= EPSILON:
                continue
            direction = (edge[0] / length, edge[1] / length)
            outward = (direction[1], -direction[0])
            lines.append(((a[0] + outward[0] * offset,
                           a[1] + outward[1] * offset), direction))
    for index, (point, direction) in enumerate(lines):
        for other_point, other_direction in lines[index + 1:]:
            denominator = _cross2(direction, other_direction)
            if abs(denominator) < 1e-14:
                continue
            fraction = _cross2(_sub2(other_point, point),
                               other_direction) / denominator
            candidates.append((point[0] + direction[0] * fraction,
                               point[1] + direction[1] * fraction))
    points = []
    for point in candidates:
        if abs(_signed_distance_fast(point, region_data)
               - offset) > tolerance:
            continue
        if not any(math.hypot(point[0] - other[0],
                              point[1] - other[1]) <= tolerance
                   for other in points):
            points.append(point)
    return [{"points": [point], "segments": [], "area": 0.0,
             "ridge": True} for point in points]


def _offset_region(loops, offset: float, _clamp: bool = True,
                   _validate: bool = True):
    """Offset loops of one planar region."""
    prepared, depths = _prepare_loops(loops)
    if not prepared:
        return [], []
    region_data = _region_cache_data(prepared, depths)
    raw, source_edges = _offset_raw_segments(prepared, offset)
    nodes, atomic = _arrangement(raw)
    faces, face_of = _arrangement_faces(nodes, atomic)
    extent = (max(1.0, max(max(abs(p[0]), abs(p[1])) for p in nodes))
              if nodes else 1.0)
    tolerance = 1e-7 * extent
    selected = set()
    for index, face in enumerate(faces):
        if face["area"] <= EPSILON:
            continue
        valid_length = 0.0
        total_length = 0.0
        points = face["points"]
        for edge_index, a in enumerate(points):
            b = points[(edge_index + 1) % len(points)]
            edge = _sub2(b, a)
            length = math.hypot(*edge)
            if length <= EPSILON:
                continue
            total_length += length
            step = min(1e-7 * extent, length * 0.001)
            sample = ((a[0] + b[0]) / 2.0 - edge[1] / length * step,
                      (a[1] + b[1]) / 2.0 + edge[0] / length * step)
            if _signed_distance_fast(
                    sample, region_data) <= offset + tolerance:
                valid_length += length
        deep_valid = any(
            _point_in_polygon2(sample, points)
            and _signed_distance_fast(sample, region_data)
            <= offset + tolerance
            for sample in _face_samples(points))
        has_hole_walk = any(
            other["area"] < -EPSILON
            and _point_in_polygon2(other["points"][0], points)
            and not any(
                _point_on_segment2(
                    other["points"][0], points[k],
                    points[(k + 1) % len(points)])
                for k in range(len(points)))
            for other in faces)
        if (total_length > 0.0 and valid_length > total_length / 2.0
                and (deep_valid or has_hole_walk)):
            selected.add(index)

    boundary = []
    result = []
    if selected:
        source_of = {}
        for u, v, source in atomic:
            source_of[(u, v)] = source
            source_of[(v, u)] = source
        for index in selected:
            for edge in faces[index]["edges"]:
                twin_face = face_of.get((edge[1], edge[0]))
                if twin_face not in selected:
                    boundary.append((edge[0], edge[1], source_of[edge]))
        for face in faces:
            if face["area"] >= -EPSILON:
                continue
            longest = max(face["edges"], key=lambda edge: math.hypot(
                nodes[edge[1]][0] - nodes[edge[0]][0],
                nodes[edge[1]][1] - nodes[edge[0]][1]))
            a, b = nodes[longest[0]], nodes[longest[1]]
            edge = _sub2(b, a)
            length = math.hypot(*edge)
            if length <= EPSILON:
                continue
            step = min(1e-7 * extent, length * 0.01)
            sample = ((a[0] + b[0]) / 2.0 - edge[1] / length * step,
                      (a[1] + b[1]) / 2.0 + edge[0] / length * step)
            midpoint = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
            inside_selected = any(
                _point_in_polygon2(midpoint, faces[index]["points"])
                and not any(
                    _point_on_segment2(
                        midpoint, faces[index]["points"][k],
                        faces[index]["points"][
                            (k + 1) % len(faces[index]["points"])])
                    for k in range(len(faces[index]["points"])))
                for index in selected)
            if (inside_selected and _signed_distance_fast(
                    sample, region_data) <= offset - step / 2.0):
                for edge in face["edges"]:
                    boundary.append((edge[0], edge[1], source_of[edge]))
        result = [loop for loop in _chain_boundary(boundary, nodes)
                  if abs(loop["area"]) > EPSILON]

    ridge = _ridge_loops(nodes, atomic, boundary, region_data,
                         source_edges, offset, extent)
    points = []
    if not result and not ridge:
        points = _collapse_points(nodes, raw, prepared, region_data, offset,
                                  extent)
    if not result and (ridge or points) and _validate and offset != 0.0:
        delta = 1e-4 * extent
        probe, _edges = _offset_region(
            prepared, offset - math.copysign(delta, offset), False, False)
        islands = [loop for loop in probe if loop["area"] > EPSILON]

        def near_island(point):
            return any(
                _point_in_polygon2(point, island["points"]) or min(
                    _distance_point_segment2(
                        point, island["points"][index],
                        island["points"][(index + 1) % len(island["points"])])
                    for index in range(len(island["points"]))) <= 3.0 * delta
                for island in islands)

        ridge = [loop for loop in ridge if any(
            near_island(((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0))
            for a, b, _source in loop["segments"])]
        points = [loop for loop in points if near_island(loop["points"][0])]
    if ridge and sum(loop["area"] for loop in result
                     if loop["area"] > 0.0) <= 1e-6 * extent * extent:
        result = []
    if result or ridge:
        return result + ridge, source_edges
    if points:
        return points, source_edges
    if offset < 0.0 and _clamp:
        low, high = 0.0, -offset
        for _round in range(20):
            middle = (low + high) / 2.0
            probe, _edges = _offset_region(prepared, -middle, False, False)
            if any(loop["area"] > EPSILON for loop in probe):
                low = middle
            else:
                high = middle
        if low <= 1e-9:
            pts = [point for loop in prepared for point in loop]
            centre = (sum(p[0] for p in pts) / len(pts),
                      sum(p[1] for p in pts) / len(pts))
            return [{"points": [centre], "segments": [], "area": 0.0,
                     "ridge": True}], source_edges
        collapse = high
        for candidate in _offset_event_candidates(prepared):
            if candidate < 0.0 and abs(-candidate - high) <= 1e-3 * extent:
                collapse = -candidate
                break
        near, _edges = _offset_region(prepared, -collapse, False)
        if not near:
            # High-symmetry polygons (such as circles) can collapse so
            # tightly that tolerance drops all arrangement faces and ridges;
            # fall back to the midpoint of each surviving island just before
            # collapse so the cap always closes cleanly.
            just_before, _edges = _offset_region(prepared, -low, False, False)
            islands = [loop for loop in just_before if loop["area"] > EPSILON]
            fallback = []
            for island in islands:
                pts = island["points"]
                centre = (sum(p[0] for p in pts) / len(pts),
                          sum(p[1] for p in pts) / len(pts))
                fallback.append({
                    "points": [centre],
                    "segments": [],
                    "area": 0.0,
                    "ridge": True,
                    "offset": -collapse,
                })
            if fallback:
                return fallback, source_edges
        for loop in near:
            loop["offset"] = -collapse
        return near, source_edges
    return [], source_edges


def _offset_event_candidates(loops):
    """Offsets where the offset topology can change."""
    prepared, _depths = _prepare_loops(loops)
    edges = []
    for loop in prepared:
        for index, a in enumerate(loop):
            b = loop[(index + 1) % len(loop)]
            edge = _sub2(b, a)
            length = math.hypot(*edge)
            if length <= EPSILON:
                edges.append(None)
                continue
            direction = (edge[0] / length, edge[1] / length)
            outward = (direction[1], -direction[0])
            edges.append((a, b, outward, _dot2(outward, a)))
    trajectories = []
    source = 0
    for loop in prepared:
        loop_trajectories = []
        for index, vertex in enumerate(loop):
            previous = edges[source + index - 1]
            current = edges[source + index]
            if previous is None or current is None:
                loop_trajectories.append(None)
                continue
            (na, nb), (nc, nd) = previous[2], current[2]
            determinant = na * nd - nb * nc
            if abs(determinant) < 1e-14:
                loop_trajectories.append(None)
                continue
            velocity = ((nd - nb) / determinant,
                        (na - nc) / determinant)
            loop_trajectories.append((vertex, velocity))
        trajectories.append(loop_trajectories)
        source += len(loop)

    candidates = set()
    flat = [item for loop in trajectories for item in loop if item]
    for point, velocity in flat:
        for edge in edges:
            if edge is None:
                continue
            _a, _b, outward, constant = edge
            coefficient = _dot2(outward, velocity) - 1.0
            if abs(coefficient) < 1e-14:
                continue
            value = -(_dot2(outward, point) - constant) / coefficient
            if math.isfinite(value):
                candidates.add(value)
    for loop, loop_trajectories in zip(prepared, trajectories):
        for index in range(len(loop)):
            first = loop_trajectories[index]
            second = loop_trajectories[(index + 1) % len(loop)]
            if first is None or second is None:
                continue
            difference = _sub2(first[0], second[0])
            velocity = _sub2(first[1], second[1])
            axis = 0 if abs(velocity[0]) >= abs(velocity[1]) else 1
            if abs(velocity[axis]) < 1e-14:
                continue
            value = -difference[axis] / velocity[axis]
            if math.isfinite(value):
                candidates.add(value)
    return sorted(candidates)


def _offset_signature(loops):
    return tuple(sorted(
        (loop["area"] > EPSILON, bool(loop.get("ridge")),
         tuple(sorted(segment[2] for segment in loop["segments"])),
         len(loop.get("points") or loop.get("points2") or ()) if loop.get("ridge") else 0)
        for loop in loops))


def _offset_event_offsets(region: _OffsetRegion, start: float, end: float,
                          candidates: Sequence[float]):
    """Topology-change offsets strictly between start and end."""
    if abs(end - start) <= EPSILON:
        return []
    low, high = min(start, end), max(start, end)
    unique_candidates: List[float] = []
    for candidate in candidates:
        if not low + 1e-9 < candidate < high - 1e-9:
            continue
        if not unique_candidates or candidate - unique_candidates[-1] > 1e-7:
            unique_candidates.append(candidate)

    events = []
    for candidate in unique_candidates:
        epsilon = min(1e-4, (candidate - low) / 3.0, (high - candidate) / 3.0)
        if epsilon <= 1e-12:
            continue
        before, _edges = _offset_region(
            region.loops, candidate - epsilon, False)
        after, _edges = _offset_region(
            region.loops, candidate + epsilon, False)
        if _offset_signature(before) != _offset_signature(after):
            events.append(candidate)
    events.sort(reverse=end < start)
    return events


def _plane_basis(normal: QVector3D):
    helper = QVector3D(0.0, 0.0, 1.0)
    if abs(float(QVector3D.dotProduct(normal, helper))) > 0.9:
        helper = QVector3D(1.0, 0.0, 0.0)
    axis_u = _unit(QVector3D.crossProduct(helper, normal))
    axis_v = QVector3D.crossProduct(normal, axis_u)
    return axis_u, axis_v


def _region_from_loops3(loops3, normal, attrs) -> _OffsetRegion:
    origin = loops3[0][0]
    axis_u, axis_v = _plane_basis(normal)
    loops2 = [
        [(float(QVector3D.dotProduct(point - origin, axis_u)),
          float(QVector3D.dotProduct(point - origin, axis_v)))
         for point in loop]
        for loop in loops3
    ]
    return _OffsetRegion(origin, axis_u, axis_v, loops2, attrs)


def _offset_regions(faces: Sequence[_FaceData], oriented_faces,
                    travel: QVector3D) -> List[_OffsetRegion]:
    boundary = _boundary_edges(faces, oriented_faces)
    groups: Dict[tuple, list] = {}
    for edge in boundary:
        normal = faces[edge.face_index].normal
        if float(QVector3D.dotProduct(normal, travel)) < 0.0:
            normal = -normal
        key = (
            round(float(normal.x()), 6),
            round(float(normal.y()), 6),
            round(float(normal.z()), 6),
            round(float(QVector3D.dotProduct(normal, edge.start)), 6),
        )
        groups.setdefault(key, []).append((edge, normal))

    regions: List[_OffsetRegion] = []
    for entries in groups.values():
        normal = entries[0][1]
        axis_u, axis_v = _plane_basis(normal)
        outgoing: Dict[tuple, list] = {}
        for edge, _normal in entries:
            outgoing.setdefault(_point_key(edge.start), []).append(edge)
        used = set()
        loops3 = []
        closed = True
        for edge, _normal in entries:
            if id(edge) in used:
                continue
            chain = [edge]
            used.add(id(edge))
            current = edge
            while _point_key(current.end) != _point_key(chain[0].start):
                candidates = [
                    candidate
                    for candidate in outgoing.get(_point_key(current.end), [])
                    if id(candidate) not in used
                ]
                if not candidates:
                    closed = False
                    break
                reverse = current.start - current.end
                reverse_angle = math.atan2(
                    float(QVector3D.dotProduct(reverse, axis_v)),
                    float(QVector3D.dotProduct(reverse, axis_u)))

                def angle_of(candidate):
                    direction = candidate.end - candidate.start
                    return math.atan2(
                        float(QVector3D.dotProduct(direction, axis_v)),
                        float(QVector3D.dotProduct(direction, axis_u)))

                ordered = sorted(candidates, key=angle_of)
                chosen = ordered[-1]
                for candidate in ordered:
                    if angle_of(candidate) < reverse_angle - 1e-12:
                        chosen = candidate
                chain.append(chosen)
                used.add(id(chosen))
                current = chosen
            if not closed:
                break
            loops3.append([item.start for item in chain])
        if not closed or not loops3:
            # Boundary does not chain inside one plane; offset each face
            # on its own plane instead of guessing a shared footprint.
            fallback: List[_OffsetRegion] = []
            for face, (outer, holes) in zip(faces, oriented_faces):
                face_normal = face.normal
                if float(QVector3D.dotProduct(face_normal, travel)) < 0.0:
                    face_normal = -face_normal
                fallback.append(_region_from_loops3(
                    [outer] + holes, face_normal, face.attrs))
            return fallback
        attrs = faces[entries[0][0].face_index].attrs
        regions.append(_region_from_loops3(loops3, normal, attrs))
    return regions


def _extract_island_components(
        regions: Sequence[_OffsetRegion]) -> List[_OffsetRegion]:
    """Split each planar region into independent connected islands.

    Each even-depth loop becomes its own component paired with its direct
    odd-depth holes, so disconnected faces and islands nested inside holes
    each build their own proportional offset ellipsoid.  Connected shapes
    with arms or corridors stay together so split sub-islands and arms
    share their level sets and produce seamless multi-closures.
    """
    components: List[_OffsetRegion] = []
    for region in regions:
        prepared, depths = _prepare_loops(region.loops)
        if not prepared:
            continue
        for outer_index, (outer, outer_depth) in enumerate(
                zip(prepared, depths)):
            if outer_depth % 2 != 0:
                continue
            owned_holes: List[List[Point2]] = []
            for hole_index, (hole, hole_depth) in enumerate(
                    zip(prepared, depths)):
                if hole_depth != outer_depth + 1 or hole_index == outer_index:
                    continue
                probe = _probe_point(hole, outer)
                if _point_in_polygon2(probe, outer):
                    owned_holes.append(hole)
            components.append(_OffsetRegion(
                region.origin,
                region.axis_u,
                region.axis_v,
                [outer] + owned_holes,
                region.attrs,
            ))
    return components


def _region_point(region: _OffsetRegion, point: Point2) -> QVector3D:
    return (region.origin + region.axis_u * point[0]
            + region.axis_v * point[1])


def _region_level(region: _OffsetRegion, offset: float):
    loops, source_edges = _offset_region(region.loops, offset)
    level_loops = []
    for loop in loops:
        level_loops.append({
            "points2": loop["points"],
            "points3": [_region_point(region, point)
                        for point in loop["points"]],
            "segments": [(a, b, source) for a, b, source in loop["segments"]],
            "area": loop["area"],
            "ridge": bool(loop.get("ridge")),
        })
    effective = offset
    for loop in loops:
        if "offset" in loop:
            effective = loop["offset"]
    return {"loops": level_loops, "source_edges": source_edges,
            "effective_offset": effective}


def _segment_at(segment, parameter: float, origin: Point2,
                direction: Point2) -> Point2:
    a, b, _source = segment
    start = _dot2(_sub2(a, origin), direction)
    end = _dot2(_sub2(b, origin), direction)
    if abs(end - start) <= EPSILON:
        return a
    fraction = (parameter - start) / (end - start)
    return (a[0] + (b[0] - a[0]) * fraction,
            a[1] + (b[1] - a[1]) * fraction)


def _clip_segment_to_level(segment, level):
    """Parts of a segment lying in the closure of a level."""
    a, b = segment
    direction = _sub2(b, a)
    length = math.hypot(*direction)
    if length <= EPSILON:
        return [(a, a)]
    parameters = [0.0, 1.0]
    for loop in level["loops"]:
        points = loop["points2"]
        for point in points:
            if _point_on_segment2(point, a, b, 1e-9):
                parameters.append(
                    _dot2(_sub2(point, a), direction) / (length * length))
        edges = []
        if len(points) >= 3 and not loop.get("ridge"):
            edges = [(points[index], points[(index + 1) % len(points)])
                     for index in range(len(points))]
        elif len(points) >= 2:
            edges = [(points[index], points[index + 1])
                     for index in range(len(points) - 1)]
        for c, d in edges:
            on_ab, _on_cd = _split_parameters(a, b, c, d)
            parameters.extend(on_ab)
    ordered = []
    for value in sorted(parameters):
        if not ordered or value - ordered[-1] > 1e-10:
            ordered.append(value)

    def point_at(value):
        return (a[0] + direction[0] * value, a[1] + direction[1] * value)

    def in_closure(point, allow_point=True):
        for loop in level["loops"]:
            points = loop["points2"]
            if len(points) == 1:
                if allow_point and math.hypot(
                        point[0] - points[0][0],
                        point[1] - points[0][1]) <= 1e-9:
                    return True
            elif loop.get("ridge"):
                if any(_point_on_segment2(point, points[index],
                                          points[index + 1], 1e-9)
                       for index in range(len(points) - 1)):
                    return True
            elif _point_in_polygon2(point, points):
                return True
        return False

    pieces = []
    covered = [False] * (len(ordered) - 1)
    for index, (start_t, end_t) in enumerate(zip(ordered, ordered[1:])):
        if end_t - start_t <= 1e-12:
            continue
        if in_closure(point_at((start_t + end_t) / 2.0), False):
            covered[index] = True
            pieces.append((point_at(start_t), point_at(end_t)))
    for index, value in enumerate(ordered):
        point = point_at(value)
        touches = ((index > 0 and covered[index - 1])
                   or (index < len(covered) and covered[index]))
        if not touches and in_closure(point):
            pieces.append((point, point))
    return pieces


def _offset_walls(lower, upper, lower_offset: float = 0.0,
                  upper_offset: float = 0.0):
    """Walls between two offset levels, as 2D point lists with level flags."""
    def by_source(level):
        grouped: Dict[int, list] = {}
        for loop in level["loops"]:
            for segment in loop["segments"]:
                grouped.setdefault(segment[2], []).append(
                    (segment, bool(loop.get("ridge"))))
        return grouped

    lower_by = by_source(lower)
    upper_by = by_source(upper)
    source_edges = lower["source_edges"] or upper["source_edges"]
    walls = []
    seen = set()

    def add(points):
        clean = []
        for point, on_upper in points:
            if (not clean or on_upper != clean[-1][1]
                    or math.hypot(point[0] - clean[-1][0][0],
                                  point[1] - clean[-1][0][1]) > 1e-12):
                clean.append((point, on_upper))
        if len(clean) > 1 and clean[0][1] == clean[-1][1] and math.hypot(
                clean[0][0][0] - clean[-1][0][0],
                clean[0][0][1] - clean[-1][0][1]) <= 1e-12:
            clean.pop()
        if len(clean) == 4:
            same = lambda i, j: (
                clean[i][1] == clean[j][1]
                and math.hypot(clean[i][0][0] - clean[j][0][0],
                               clean[i][0][1] - clean[j][0][1]) <= 1e-12)
            if same(0, 2):
                clean = clean[1:]
            elif same(1, 3):
                clean = [clean[0], clean[1], clean[3]]
        changed = True
        while changed and len(clean) > 3:
            changed = False
            for index in range(len(clean)):
                previous = clean[index - 1]
                current = clean[index]
                following = clean[(index + 1) % len(clean)]
                if not (previous[1] == current[1] == following[1]):
                    continue
                first = _sub2(current[0], previous[0])
                second = _sub2(following[0], current[0])
                if (abs(_cross2(first, second)) <= 1e-12
                        and _dot2(first, second) > 0.0):
                    del clean[index]
                    changed = True
                    break
        if len(clean) < 3:
            return
        area = 0.0
        for index, (point, _flag) in enumerate(clean):
            following = clean[(index + 1) % len(clean)][0]
            area += point[0] * following[1] - following[0] * point[1]
        if len({flag for _point, flag in clean}) == 1 and abs(area) <= 1e-14:
            return
        key = tuple((round(p[0], 9), round(p[1], 9), flag)
                    for p, flag in clean)
        reverse = tuple(reversed(key))
        if key not in seen and reverse not in seen:
            seen.add(key)
            walls.append(clean)

    def shifted(segment, source, delta):
        start, end = source_edges[source]
        edge = _sub2(end, start)
        length = math.hypot(*edge)
        outward = (edge[1] / length, -edge[0] / length)
        return tuple((point[0] + outward[0] * delta,
                      point[1] + outward[1] * delta)
                     for point in segment[:2])

    def terminate(present, source, present_is_lower):
        other = upper if present_is_lower else lower
        delta = (upper_offset - lower_offset if present_is_lower
                 else lower_offset - upper_offset)
        target = shifted(present, source, delta)
        for c, d in _clip_segment_to_level(target, other):
            a, b = present[0], present[1]
            if present_is_lower:
                if c == d:
                    add([(a, False), (b, False), (c, True)])
                else:
                    add([(a, False), (b, False), (d, True), (c, True)])
            else:
                if c == d:
                    add([(b, True), (a, True), (c, False)])
                else:
                    add([(b, True), (a, True), (c, False), (d, False)])

    for source in sorted(set(lower_by) | set(upper_by)):
        if source < 0 or source >= len(source_edges):
            continue
        lower_entries = lower_by.get(source, [])
        upper_entries = upper_by.get(source, [])
        lower_segments = [segment for segment, _ridge in lower_entries]
        upper_segments = [segment for segment, _ridge in upper_entries]
        lower_ridge = bool(lower_entries) and all(
            ridge for _segment, ridge in lower_entries)
        upper_ridge = bool(upper_entries) and all(
            ridge for _segment, ridge in upper_entries)
        if (any(not ridge for _segment, ridge in lower_entries)
                and any(not ridge for _segment, ridge in upper_entries)):
            lower_segments = [segment for segment, ridge in lower_entries
                              if not ridge]
            lower_ridge = False
        if lower_ridge and upper_ridge:
            continue
        if not lower_segments or not upper_segments:
            if lower_segments and not lower_ridge:
                for segment in lower_segments:
                    terminate(segment, source, True)
            if upper_segments and not upper_ridge:
                for segment in upper_segments:
                    terminate(segment, source, False)
            continue
        if len(lower_segments) == 1 and len(upper_segments) == 1:
            a, b, _s = lower_segments[0]
            c, d, _s = upper_segments[0]
            if _dot2(_sub2(b, a), _sub2(d, c)) < 0.0:
                c, d = d, c
            add([(a, False), (b, False), (d, True), (c, True)])
            continue

        origin0, edge_end0 = source_edges[source]
        direction0 = _sub2(edge_end0, origin0)
        length0 = math.hypot(*direction0)
        direction0 = (direction0[0] / length0, direction0[1] / length0)

        def chain_points(segments):
            intervals = []
            points = []
            for segment in segments:
                values = sorted(_dot2(_sub2(point, origin0), direction0)
                                for point in segment[:2])
                intervals.append(values)
                points.extend(segment[:2])
            intervals.sort()
            covered_until = intervals[0][1]
            for start_value, end_value in intervals[1:]:
                if start_value > covered_until + 1e-9:
                    return None
                covered_until = max(covered_until, end_value)
            unique = []
            for point in sorted(points, key=lambda point: _dot2(
                    _sub2(point, origin0), direction0)):
                if not unique or math.hypot(
                        point[0] - unique[-1][0],
                        point[1] - unique[-1][1]) > 1e-12:
                    unique.append(point)
            return unique

        if len(lower_segments) == 1 and len(upper_segments) > 1:
            chain = chain_points(upper_segments)
            if chain is not None:
                a, b, _s = lower_segments[0]
                if _dot2(_sub2(b, a), direction0) < 0.0:
                    chain = list(reversed(chain))
                add([(a, False), (b, False)]
                    + [(point, True) for point in reversed(chain)])
                continue
        if len(upper_segments) == 1 and len(lower_segments) > 1:
            chain = chain_points(lower_segments)
            if chain is not None:
                c, d, _s = upper_segments[0]
                if _dot2(_sub2(d, c), direction0) < 0.0:
                    c, d = d, c
                add([(point, False) for point in chain]
                    + [(d, True), (c, True)])
                continue

        def span(segment):
            values = [_dot2(_sub2(segment[0], origin0), direction0),
                      _dot2(_sub2(segment[1], origin0), direction0)]
            return min(values), max(values)

        covered_lower = []
        covered_upper = []
        for lower_segment in lower_segments:
            lower_span = span(lower_segment)
            for upper_segment in upper_segments:
                upper_span = span(upper_segment)
                start = max(lower_span[0], upper_span[0])
                end = min(lower_span[1], upper_span[1])
                if end - start <= 1e-12:
                    continue
                covered_lower.append((start, end))
                covered_upper.append((start, end))
                add([(_segment_at(lower_segment, start, origin0, direction0), False),
                     (_segment_at(lower_segment, end, origin0, direction0), False),
                     (_segment_at(upper_segment, end, origin0, direction0), True),
                     (_segment_at(upper_segment, start, origin0, direction0), True)])

        def uncovered(segments, covered):
            pieces = []
            for segment in segments:
                start, end = span(segment)
                cuts = sorted([start, end] + [
                    value for interval in covered for value in interval
                    if start < value < end])
                for piece_start, piece_end in zip(cuts, cuts[1:]):
                    if piece_end - piece_start <= 1e-12:
                        continue
                    middle = (piece_start + piece_end) / 2.0
                    if any(low - 1e-12 <= middle <= high + 1e-12
                           for low, high in covered):
                        continue
                    pieces.append((
                        _segment_at(segment, piece_start, origin0, direction0),
                        _segment_at(segment, piece_end, origin0, direction0),
                        source))
            return pieces

        if not lower_ridge:
            for piece in uncovered(lower_segments, covered_lower):
                terminate(piece, source, True)
        if not upper_ridge:
            for piece in uncovered(upper_segments, covered_upper):
                terminate(piece, source, False)
    return walls


def _add_offset_cap(mesh, region: _OffsetRegion, level,
                    normal: QVector3D, height: float, reverse: bool):
    outers = [loop for loop in level["loops"] if loop["area"] > EPSILON]
    holes = [loop for loop in level["loops"] if loop["area"] < -EPSILON]
    shift = normal * height
    for outer in outers:
        owned = []
        for hole in holes:
            containers = [
                candidate for candidate in outers
                if _point_in_polygon2(hole["points2"][0],
                                      candidate["points2"])
            ]
            if containers and min(
                    containers, key=lambda item: item["area"]) is outer:
                owned.append(hole)
        outer_points = [point + shift for point in outer["points3"]]
        hole_points = [[point + shift for point in hole["points3"]]
                       for hole in owned]
        if reverse:
            outer_points.reverse()
            hole_points = [list(reversed(loop)) for loop in hole_points]
        _add_mesh_face(mesh, outer_points, region.attrs, hole_points)


def _max_inset_for_region(region: _OffsetRegion,
                          candidates: Sequence[float] = ()) -> float:
    """Maximum inward offset distance at which the region collapses."""
    xs = [p[0] for loop in region.loops for p in loop]
    ys = [p[1] for loop in region.loops for p in loop]
    if not xs:
        return 0.0
    width = max(xs) - min(xs)
    depth = max(ys) - min(ys)
    extent = max(width, depth)
    if extent <= EPSILON:
        return 0.0

    low = 0.0
    high = min(width, depth) * 0.5 + 1e-6 * extent
    probe, _edges = _offset_region(region.loops, -high, False, False)
    while any(loop["area"] > EPSILON for loop in probe):
        low = high
        high *= 2.0
        if high > extent * 4.0:
            break
        probe, _edges = _offset_region(region.loops, -high, False, False)

    for _ in range(36):
        middle = (low + high) / 2.0
        probe, _edges = _offset_region(region.loops, -middle, False, False)
        if any(loop["area"] > EPSILON for loop in probe):
            low = middle
        else:
            high = middle

    collapse = high
    if not candidates:
        candidates = _offset_event_candidates(region.loops)
    for candidate in candidates:
        if candidate < 0.0 and abs(-candidate - high) <= 1e-3 * extent:
            collapse = -candidate
            break
    return collapse


def _ellipsoid_height(offset: float, max_inset: float,
                      height_scale: float) -> float:
    """Positive ellipsoid height corresponding to a signed inset offset."""
    if max_inset <= EPSILON:
        return 0.0
    ratio = max(0.0, min(1.0, 1.0 + offset / max_inset))
    return max_inset * math.sqrt(max(0.0, 1.0 - ratio * ratio)) * height_scale


def _build_component_ellipsoid(mesh: Mesh, region: _OffsetRegion,
                               normal: QVector3D, profile_steps: int,
                               height_scale: float):
    """Build a symmetric offset-based ellipsoid for one island component."""
    max_inset = _max_inset_for_region(region)
    if max_inset <= EPSILON:
        return

    cache: Dict[float, dict] = {}
    sig_cache: Dict[float, tuple] = {}

    def level_for(offset: float):
        key = round(offset, 10)
        if key not in cache:
            level = _region_level(region, offset)
            cache[key] = level
            sig_cache[key] = _offset_signature(level["loops"])
        return cache[key]

    def sig_for(offset: float):
        key = round(offset, 10)
        if key not in sig_cache:
            level_for(offset)
        return sig_cache[key]

    min_span = max(max_inset * 1e-3, 1e-6)

    def subdivide_offsets(a_off: float, b_off: float, depth: int = 0) -> List[float]:
        """Insert a midpoint only where the offset topology changes."""
        if depth >= 3 or abs(b_off - a_off) <= min_span:
            return [b_off]
        if sig_for(a_off) == sig_for(b_off):
            return [b_off]
        mid_off = (a_off + b_off) * 0.5
        return (subdivide_offsets(a_off, mid_off, depth + 1)
                + subdivide_offsets(mid_off, b_off, depth + 1))

    # Precompute the ordered sequence of (offset, height) steps and walls once,
    # then mirror them onto both the upper (+normal) and lower (-normal) halves.
    previous_offset = 0.0
    previous_height = 0.0
    previous_level = level_for(0.0)
    slices = []

    for step in range(1, profile_steps + 1):
        angle = (math.pi / 2.0) * step / profile_steps
        target_offset = -max_inset * (1.0 - math.cos(angle))
        if abs(target_offset - previous_offset) <= EPSILON:
            continue
        sub_offsets = (subdivide_offsets(previous_offset, target_offset)
                       if step < profile_steps else [target_offset])

        for current_offset in sub_offsets:
            if abs(current_offset - previous_offset) <= EPSILON:
                continue
            current_height = _ellipsoid_height(
                current_offset, max_inset, height_scale)
            current_level = level_for(current_offset)
            walls = _offset_walls(
                previous_level,
                current_level,
                previous_level.get("effective_offset", previous_offset),
                current_level.get("effective_offset", current_offset),
            )
            if walls:
                slices.append((previous_height, current_height, walls))
            previous_offset = current_offset
            previous_height = current_height
            previous_level = current_level

    for sign in (-1.0, 1.0):
        for prev_h, curr_h, walls in slices:
            shift_prev = normal * (sign * prev_h)
            shift_curr = normal * (sign * curr_h)
            for wall2 in walls:
                points = [
                    _region_point(region, point2)
                    + (shift_curr if on_upper else shift_prev)
                    for point2, on_upper in wall2
                ]
                if sign < 0.0:
                    points.reverse()
                _add_wall(mesh, points, region.attrs)
        # If any surviving positive-area island remains at the final clamped
        # offset, cap it cleanly so the mesh stays closed.
        if any(loop["area"] > EPSILON for loop in previous_level["loops"]):
            _add_offset_cap(
                mesh, region, previous_level, normal,
                sign * previous_height, reverse=(sign < 0.0))


def _count_islands(faces: Sequence[_FaceData]) -> int:
    if not faces:
        return 0
    normal = _dominant_normal(faces)
    oriented_faces = _oriented_face_loops(faces, normal)
    regions = _offset_regions(faces, oriented_faces, normal)
    return len(_extract_island_components(regions))


def _build_mesh(faces: Sequence[_FaceData], profile_steps: int,
                height_scale: float = 1.0) -> Tuple[Mesh, int]:
    if not faces:
        raise ValueError("Select at least one usable face.")
    if not math.isfinite(height_scale) or height_scale <= EPSILON:
        raise ValueError("The total height scale must be a positive number.")
    if profile_steps < 2:
        raise ValueError("Use at least two profile loops per half.")

    normal = _dominant_normal(faces)
    oriented_faces = _oriented_face_loops(faces, normal)
    regions = _offset_regions(faces, oriented_faces, normal)
    components = _extract_island_components(regions)
    if not components:
        raise ValueError("The selection has no usable boundary loop to offset.")

    mesh = Mesh()
    for component in components:
        _build_component_ellipsoid(
            mesh, component, normal, profile_steps, height_scale)
    return mesh, len(components)


def _run(app, profile_steps: int, height_scale: float = 1.0,
         subtract: bool = False,
         target: Optional[Group] = None,
         stretch: Sequence[float] = (1.0, 1.0, 1.0)):
    if subtract and target is None:
        raise ValueError(
            "Select the body group to subtract from, next to the profile "
            "face(s).")
    if stretch is None:
        stretch = (1.0, 1.0, 1.0)
    stretch = tuple(float(value) for value in stretch)
    if len(stretch) != 3 or any(
            not math.isfinite(value) or value <= EPSILON
            for value in stretch):
        raise ValueError("The cutter stretch factors must be positive numbers.")

    faces = _collect_selection(
        app.scene, (target,) if subtract and target is not None else ())
    if not faces:
        raise ValueError(
            "Select at least one face directly or a group containing faces.")
    mesh, island_count = _build_mesh(faces, profile_steps, height_scale)
    if not getattr(mesh, "faces", None):
        raise ValueError("No approximation geometry was generated.")

    if subtract:
        if not SOLIDS_OK:
            raise RuntimeError(
                "The Boolean subtract needs the IngeTrazo solid engine: "
                f"{SOLIDS_ERROR}")
        _stretch_mesh(mesh, _stretch_center(faces), stretch)
        cutter = Group(mesh, name=f"{PLUGIN_NAME} cutter")
        command = _SolidOperationCommand(_SUBTRACT, [cutter, target])
        try:
            command.prepare()
        except _SolidError as exc:
            raise RuntimeError(
                f"The Boolean subtract could not cut the body: {exc}")
        app.viewport.history.execute(command)
        error = getattr(app.viewport.history, "last_error", None)
        if error:
            raise RuntimeError(
                f"IngeTrazo could not cut the body: {error}")
        created = list(command.created or ())
        result = created[0] if created else target
        notify = getattr(app.viewport, "notify_scene_changed", None)
        if callable(notify):
            notify()
        app.viewport.update()
        app.viewport.flash_status(
            f"{PLUGIN_NAME} cut the body with a {stretch[0]:g}x"
            f"{stretch[1]:g}x{stretch[2]:g} stretched cutter "
            f"({island_count} island(s), {profile_steps} profile loop(s)).",
            5000)
        return len(getattr(getattr(result, "mesh", None), "faces", ()) or ())

    def mutate(scene):
        result = Group(mesh, name=PLUGIN_NAME)
        active_layer = getattr(scene, "active_layer", None)
        if active_layer is not None:
            result.layer = active_layer
        scene.groups.append(result)
        scene.selection.clear()
        scene.selection.add(result)
        scene.version = getattr(scene, "version", 0) + 1

    app.viewport.history.execute(SnapshotImport(mutate))
    error = getattr(app.viewport.history, "last_error", None)
    if error:
        raise RuntimeError(
            f"IngeTrazo could not create the approximation: {error}")
    notify = getattr(app.viewport, "notify_scene_changed", None)
    if callable(notify):
        notify()
    app.viewport.update()
    app.viewport.flash_status(
        f"{PLUGIN_NAME} created for {island_count} island(s) with "
        f"{profile_steps} profile loop(s) and {height_scale:g}x height.", 5000)
    return len(mesh.faces)


class EllipsoidApproximationPanel:
    def __init__(self, app):
        self._app = app
        self.widget = QWidget()
        self._build()

    def _build(self):
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        intro = QLabel(
            "Build rounded solids from selected faces using parallel edge "
            "offset instead of centroid scaling. Disconnected faces, holes, "
            "and split arms become separate islands with multi-closure "
            "ridges at each offset collapse.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        layout.addWidget(QLabel("Profile loops per half"))
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(2, 128)
        self.steps_spin.setValue(24)
        self.steps_spin.setToolTip(
            "More loops produce a smoother ellipsoid profile.")
        layout.addWidget(self.steps_spin)

        layout.addWidget(QLabel("Total extrusion height scale"))
        self.height_spin = QDoubleSpinBox()
        self.height_spin.setRange(0.1, 5.0)
        self.height_spin.setDecimals(2)
        self.height_spin.setSingleStep(0.1)
        self.height_spin.setValue(1.0)
        self.height_spin.setSuffix("x")
        self.height_spin.setToolTip(
            "Scale the full top-to-bottom height without changing the "
            "selected face's width.")
        layout.addWidget(self.height_spin)

        self.status = QLabel("Select face(s) or a group containing faces.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.create_button = QPushButton("Create Ellipsoid Approximation")
        self.create_button.setStyleSheet("font-weight: bold; padding: 8px;")
        self.create_button.clicked.connect(self._create)
        layout.addWidget(self.create_button)
        layout.addStretch(1)
        self.refresh()

    def refresh(self):
        try:
            faces = _collect_selection(self._app.scene)
            islands = _count_islands(faces) if faces else 0
            self.status.setText(
                f"Selected geometry: {len(faces)} face(s), "
                f"{islands} island(s).")
            self.create_button.setEnabled(bool(faces))
        except Exception as exc:
            self.status.setText(f"Could not read the selection: {exc}")
            self.create_button.setEnabled(False)

    def _create(self):
        try:
            face_count = _run(
                self._app,
                self.steps_spin.value(),
                self.height_spin.value(),
            )
            QMessageBox.information(
                self.widget, PLUGIN_NAME,
                f"Created the approximation with {face_count} faces.")
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.warning(self.widget, PLUGIN_NAME, str(exc))
        self.refresh()


def setup(app):
    if not CORE_OK:
        QMessageBox.critical(
            None, PLUGIN_NAME,
            f"IngeTrazo core is unavailable: {CORE_ERROR}")
        return
    try:
        panel = EllipsoidApproximationPanel(app)
        dock = app.add_panel(
            PLUGIN_NAME, panel.widget, name="ellipsoid_approximation")
        app.add_menu_action(
            "Ellipsoid Approximation…",
            lambda: app.show_panel(dock),
            tip=("Create offset-based ellipsoid approximations with islands "
                 "and multi-closures from selected faces."))
        try:
            app.on_document_changed(panel.refresh)
        except Exception:
            pass
        panel.refresh()
    except Exception:
        traceback.print_exc()
        QMessageBox.critical(
            None, PLUGIN_NAME,
            "Could not load the plugin.\n" + traceback.format_exc())
