"""Ellipsoid Approximation — IngeTrazo plugin."""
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


@dataclass
class _FaceData:
    outer: List[QVector3D]
    attrs: dict
    normal: QVector3D


@dataclass
class _BoundaryEdge:
    face_index: int
    start: QVector3D
    end: QVector3D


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
    attrs = copy.deepcopy(dict(getattr(face, "attrs", {}) or {}))
    return _FaceData(outer, attrs, normal)


def _face_key(face: _FaceData):
    return tuple(sorted(_point_key(point) for point in face.outer))


def _face_matrices(scene) -> Dict[int, object]:
    """World matrix of every face object placed in the scene.

    A face picked directly carries no placement of its own: when it lives in
    a group or component instance its points are still local, so the matrix
    of the placement it belongs to has to be applied. The first placement
    wins when a component's mesh is shared by several instances.
    """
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
    """The body group the Boolean subtract cuts, when the selection says so.

    The established convention of the modelling plugins is
    ``face(s) + one target group``: the faces describe the profile and the
    group is the body. With only faces, or only groups, there is no target
    and the plugin keeps its old behaviour.
    """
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


def _pivot(faces: Sequence[_FaceData]) -> QVector3D:
    unique = {}
    for face in faces:
        for point in face.outer:
            unique.setdefault(_point_key(point), point)
    if not unique:
        raise ValueError("The selection contains no usable face vertices.")
    points = list(unique.values())
    return QVector3D(
        sum(point.x() for point in points) / len(points),
        sum(point.y() for point in points) / len(points),
        sum(point.z() for point in points) / len(points),
    )


def _stretch_mesh(mesh: Mesh, centre: QVector3D,
                  factors: Sequence[float]) -> Mesh:
    """Scale every vertex of ``mesh`` about ``centre``, per world axis.

    Repeated stretches compose into one anisotropic scale, so a factor above
    1 along an in-plane axis turns a round profile into an elongated slot
    (rasgo) without rebuilding the level set.
    """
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


def _boundary_edges(faces, oriented_faces) -> List[_BoundaryEdge]:
    incidents: Dict[tuple, list] = {}
    for face_index, outer in enumerate(oriented_faces):
        for index, start in enumerate(outer):
            end = outer[(index + 1) % len(outer)]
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


def _oriented_face_loops(faces, normal):
    oriented = []
    for face in faces:
        outer = list(face.outer)
        if float(QVector3D.dotProduct(_newell(outer), normal)) < 0.0:
            outer.reverse()
        oriented.append(outer)
    return oriented


def _add_mesh_face(mesh, points, attrs=None):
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

    first = [clean[0], clean[1], clean[2]]
    second = [clean[0], clean[2], clean[3]]
    if _unit(_newell(first)) is not None:
        _add_mesh_face(mesh, first, attrs)
    if _unit(_newell(second)) is not None:
        _add_mesh_face(mesh, second, attrs)


def _scaled_point(point, centre, normal, scale, height):
    return centre + (point - centre) * scale + normal * height


def _dominant_normal(faces):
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


def _circle_info(loop, normal):
    centre = QVector3D(
        sum(point.x() for point in loop) / len(loop),
        sum(point.y() for point in loop) / len(loop),
        sum(point.z() for point in loop) / len(loop),
    )
    radii = [(point - centre).length() for point in loop]
    radius = sum(radii) / len(radii)
    if radius <= EPSILON:
        return None
    tolerance = max(radius * 0.025, 1e-6)
    if max(radii) - min(radii) > tolerance:
        return None
    if any(
        abs(float(QVector3D.dotProduct(point - centre, normal))) > tolerance
        for point in loop
    ):
        return None
    return centre, radius


def _circle_basis(loop, centre, normal):
    for point in loop:
        relative = point - centre
        projected = relative - normal * QVector3D.dotProduct(relative, normal)
        axis_u = _unit(projected)
        if axis_u is not None:
            axis_v = _unit(QVector3D.crossProduct(normal, axis_u))
            if axis_v is not None:
                return axis_u, axis_v
    raise ValueError("The selected circle has no usable plane basis.")


def _build_sphere(mesh, face, normal, centre, radius, profile_steps,
                  height_scale):
    outline = list(face.outer)
    attrs = face.attrs
    for sign in (-1.0, 1.0):
        previous = outline
        for step in range(1, profile_steps):
            angle = (math.pi / 2.0) * step / profile_steps
            scale = math.cos(angle)
            height = sign * radius * math.sin(angle) * height_scale
            current = [
                _scaled_point(point, centre, normal, scale, height)
                for point in outline
            ]
            for index, start in enumerate(previous):
                following = (index + 1) % len(previous)
                wall = [
                    previous[index], previous[following],
                    current[following], current[index],
                ]
                if sign < 0.0:
                    wall.reverse()
                _add_wall(mesh, wall, attrs)
            previous = current

        apex = centre + normal * (sign * radius * height_scale)
        for index, start in enumerate(previous):
            following = (index + 1) % len(previous)
            triangle = [start, previous[following], apex]
            if sign < 0.0:
                triangle.reverse()
            _add_mesh_face(mesh, triangle, attrs)


def _build_symmetric_loft(mesh, faces, normal, profile_steps,
                          height_scale):
    centre = _pivot(faces)
    oriented_faces = _oriented_face_loops(faces, normal)
    boundary = _boundary_edges(faces, oriented_faces)
    if not boundary:
        raise ValueError("The selection has no usable outer boundary.")
    radius = max(
        (point - centre).length()
        for face in faces for point in face.outer
    )
    if radius <= EPSILON:
        raise ValueError("The selected face is too small to approximate.")

    for sign in (-1.0, 1.0):
        previous_scale = 1.0
        previous_height = 0.0
        for step in range(1, profile_steps):
            angle = (math.pi / 2.0) * step / profile_steps
            current_scale = math.cos(angle)
            current_height = (
                sign * radius * math.sin(angle) * height_scale)
            for edge in boundary:
                previous_start = _scaled_point(
                    edge.start, centre, normal,
                    previous_scale, previous_height)
                previous_end = _scaled_point(
                    edge.end, centre, normal,
                    previous_scale, previous_height)
                current_start = _scaled_point(
                    edge.start, centre, normal,
                    current_scale, current_height)
                current_end = _scaled_point(
                    edge.end, centre, normal,
                    current_scale, current_height)
                wall = [
                    previous_start, previous_end,
                    current_end, current_start,
                ]
                if sign < 0.0:
                    wall.reverse()
                _add_wall(mesh, wall, faces[edge.face_index].attrs)
            previous_scale = current_scale
            previous_height = current_height

        apex = centre + normal * (sign * radius * height_scale)
        for edge in boundary:
            start = _scaled_point(
                edge.start, centre, normal, previous_scale, previous_height)
            end = _scaled_point(
                edge.end, centre, normal, previous_scale, previous_height)
            triangle = [start, end, apex]
            if sign < 0.0:
                triangle.reverse()
            _add_mesh_face(mesh, triangle, faces[edge.face_index].attrs)


def _build_mesh(faces: Sequence[_FaceData], profile_steps: int,
                height_scale: float = 1.0) -> Mesh:
    if not faces:
        raise ValueError("Select at least one usable face.")
    if not math.isfinite(height_scale) or height_scale <= EPSILON:
        raise ValueError("The total height scale must be a positive number.")
    if profile_steps < 2:
        raise ValueError("Use at least two profile loops per half.")
    mesh = Mesh()
    normal = _dominant_normal(faces)
    if len(faces) == 1:
        face = faces[0]
        outer_circle = _circle_info(face.outer, normal)
        if outer_circle is not None:
            centre, radius = outer_circle
            _build_sphere(
                mesh, face, normal, centre, radius,
                profile_steps, height_scale)
            return mesh

    _build_symmetric_loft(
        mesh, faces, normal, profile_steps, height_scale)
    return mesh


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
    mesh = _build_mesh(faces, profile_steps, height_scale)
    if not getattr(mesh, "faces", None):
        raise ValueError("No approximation geometry was generated.")

    if subtract:
        if not SOLIDS_OK:
            raise RuntimeError(
                "The Boolean subtract needs the IngeTrazo solid engine: "
                f"{SOLIDS_ERROR}")
        _stretch_mesh(mesh, _pivot(faces), stretch)
        cutter = Group(mesh, name=f"{PLUGIN_NAME} cutter")
        command = _SolidOperationCommand(_SUBTRACT, [cutter, target])
        try:
            # Run it now so the reason (not a solid, no overlap) reaches the
            # user: History.execute would swallow it into last_error.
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
            f"({profile_steps} profile loop(s)).", 5000)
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
        raise RuntimeError(f"IngeTrazo could not create the approximation: {error}")
    notify = getattr(app.viewport, "notify_scene_changed", None)
    if callable(notify):
        notify()
    app.viewport.update()
    app.viewport.flash_status(
        f"{PLUGIN_NAME} created with {profile_steps} profile loop(s) and "
        f"{height_scale:g}x height.", 5000)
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
            "Build a rounded solid from selected faces. Circular faces become "
            "spheres; other faces use a symmetric ellipsoid loft.")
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
            self.status.setText(
                f"Selected geometry: {len(faces)} face(s).")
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
            tip=("Create sphere- and ellipsoid-like approximations "
                 "from selected faces."))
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
