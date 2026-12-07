# Problem 2: High-Level Architecture for Part Position and Dimension Verification

## 1. Objective

The objective is to verify whether each component in a real-world assembly is positioned correctly, correctly oriented and within the expected dimensional tolerances compared with its corresponding CAD model.

The proposed system should detect:

- Incorrect component positions.
- Component rotation or orientation errors.
- Components with incorrect dimensions.
- Missing or incorrectly assembled components.

## 2. Proposed System Architecture

### Step 1: Input Data

The system accepts:

- A CAD model containing the expected assembly geometry.
- Real images or 3D scans of the physical assembly.
- Component names and their corresponding CAD information.
- Manufacturing tolerances for position and dimensions.

### Step 2: CAD Data Processing

The CAD model is processed to extract:

- Individual component geometry.
- Component dimensions such as length, width, height and diameter.
- Expected component positions and orientations.
- Reference coordinates for each component.

Each component is stored separately with its expected geometric properties.

CAD formats such as STEP can be processed using CAD tools or APIs such as FreeCAD.

### Step 3: Real Image Preprocessing

The physical assembly image is preprocessed using:

- Image resizing and normalization.
- Noise reduction.
- Contrast enhancement.
- Background removal where necessary.

This improves the quality of subsequent detection.

### Step 4: Component Detection

Computer vision techniques are used to identify individual components in the real-world assembly.

Possible methods include:

- Feature matching using ORB.
- Contour and edge detection.
- Object detection models such as YOLO.
- Image segmentation for separating overlapping components.

Each detected component is assigned a component identity.

### Step 5: Coordinate Registration

The real assembly and CAD model must be brought into a common coordinate system.

This can be achieved using:

- Camera calibration.
- Reference markers or known geometric points.
- Feature-based alignment.
- Perspective transformation for suitable 2D inspection tasks.
- 3D registration for point-cloud data.

For accurate 3D inspection, depth cameras, structured-light scanners or other 3D measurement systems can provide point-cloud data.

A single ordinary 2D image generally cannot provide reliable real-world scale and complete 3D position and orientation without additional calibration, known reference dimensions or depth information.

### Step 6: Position and Orientation Verification

The detected component position is compared with its expected CAD position.

For 3D inspection, the system calculates:

- Translation error along X, Y and Z axes.
- Rotation error around the three axes.

If the measured error exceeds the predefined tolerance, the component is flagged for inspection.

### Step 7: Dimension Verification

The detected component dimensions are compared with the dimensions extracted from CAD.

For each dimension:

**Dimension Error = |Measured Dimension − CAD Dimension|**

The system checks whether the difference is within the allowed manufacturing tolerance.

Reliable dimensional verification requires calibrated image measurements or suitable 3D measurement data.

### Step 8: Final Decision and Report

The system generates a component-wise inspection report containing:

- Component name.
- Detection status.
- Expected and actual position.
- Expected and measured dimensions.
- Position and dimension deviations.
- Final status: `PASS`, `FAIL` or `NEEDS REVIEW`.

Components within the specified tolerances are marked `PASS`. Components exceeding tolerances are marked `FAIL`, while uncertain detections are marked `NEEDS REVIEW`.

## 3. Technologies

| Module | Suggested Technology |
|---|---|
| Image processing | OpenCV |
| CAD geometry extraction | FreeCAD / CAD APIs |
| Feature matching | ORB |
| Object detection | YOLO |
| Image segmentation | OpenCV / Deep Learning |
| 3D point-cloud processing | Open3D |
| Numerical calculations | NumPy |
| Final reporting | Python, CSV and visual reports |

## 4. Expected Output

The system produces a component-wise inspection report. Each component is compared against its corresponding CAD reference.

The report highlights missing components, incorrect positions, orientation errors and dimensional deviations. Components within the allowed tolerances are marked `PASS`, components exceeding tolerances are marked `FAIL`, and uncertain detections are marked `NEEDS REVIEW`.

## 5. Conclusion

The proposed architecture combines CAD geometry extraction, computer vision, coordinate registration and geometric comparison to automate assembly inspection.

The system can begin with calibrated 2D image-based inspection and be extended to 3D inspection using depth cameras or structured-light scanners. The 3D approach can provide more reliable position, orientation and dimensional measurements for complex assemblies.