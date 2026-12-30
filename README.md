# Ellipsoid Approximation

**An IngeTrazo plugin for creating soft, rounded, organic 3D forms.**

## Overview

Ellipsoid Approximation is a plugin for IngeTrazo that transforms selected faces into rounded, volumetric geometry using ellipsoidal profiles.

It provides a practical way to create smooth, soft-looking elements from existing geometry, making it particularly interesting for product design, industrial design, furniture, conceptual modeling, and architectural forms.

Ellipsoids are widely used in design because they combine structural efficiency, aerodynamic properties, ergonomic comfort, and an organic, fluid aesthetic.

<img width="640" height="432" alt="Ellip" src="https://github.com/user-attachments/assets/417fa738-0f28-4922-8953-9751b3d438c6" />

## Features

- **Ellipsoid generation:** Creates rounded 3D forms from selected faces.
- **Spherical approximation:** Circular selected faces can be converted into sphere-like geometry.
- **Symmetrical lofting:** Other face profiles are transformed into rounded solids through a sequence of profile loops.
- **Adjustable smoothness:** Control the number of profile loops to refine the resulting shape.
- **Height control:** Adjust the total extrusion height while preserving the selected profile width.
- **Multiple islands:** Creates cutouts (holes) using parallel edge offsets instead of centroid scaling, closing each arm or split island at its own reduction ridge or collapse point.
- **Geometry integration:** Generated geometry is added to the active IngeTrazo document.
- **Face attributes:** Preserves available face attributes during geometry generation.
- **History integration:** Supports IngeTrazo's undo/redo workflow.

## Parameters

| Parameter | Description |
|---|---|
| Profile loops per half | Controls the number of profile subdivisions. Higher values produce smoother results. |
| Total extrusion height scale | Adjusts the overall height of the generated form. |

## How to Use

1. Open IngeTrazo.
2. Select one or more faces, or a group containing faces.
3. Open the **Ellipsoid Approximation** panel.
4. Adjust the profile loop count and total extrusion height.
5. Click **Create Ellipsoid Approximation**.
6. The generated geometry will be added to the current document.

Experiment with different profile shapes and height values to create a variety of rounded forms.

## Design Applications

Ellipsoidal geometry is especially useful for creating:

- Soft and ergonomic product forms.
- Organic furniture components.
- Smooth architectural details.
- Aerodynamic design concepts.
- Decorative elements and sculptural volumes.
- Fluid transitions between geometric shapes.

Its combination of structural efficiency, aerodynamic characteristics, ergonomic potential, and organic appearance makes the ellipsoid a versatile design element.

## Compatibility

**Tested with:** IngeTrazo 0.6.4.2

The plugin requires the IngeTrazo application and its Python environment with PySide6.

## Installation

1. Copy `ellipsoid_approximation.py` into the IngeTrazo plugins directory.
2. Restart IngeTrazo, or reload the plugin if your installation supports plugin reloading.
3. Open the **Ellipsoid Approximation** panel from the application interface.

## License

This project is licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**.

You are free to use, study, modify, and redistribute this software under the terms of the GNU General Public License, version 3 or, at your option, any later version.

See the [GNU General Public License](https://www.gnu.org/licenses/gpl-3.0.html) for the complete license text.

SPDX-License-Identifier: `GPL-3.0-or-later`

---

**Ellipsoid Approximation — Transforming simple profiles into soft, organic 3D forms.**
