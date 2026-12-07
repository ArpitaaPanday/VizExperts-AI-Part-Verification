# Problem 1: Component Presence Detection

## 1. Objective

The objective is to identify whether components listed in the CAD part inventory are present or missing in real-world assembly images. The system aims to highlight detected and missing components to make inspection easier.

## 2. Dataset Understanding

The provided dataset contains:

- A reference real-world assembly image (`BG_00.png`).
- A CAD-related image (`FG_00.png`).
- A labelled CAD mask (`Mask_00_00.bmp`).
- A JSON file (`0000.json`) mapping stencil labels to component names.
- Three test images containing real-world assemblies.

The JSON file contains 32 component entries. The CAD mask provides pixel-level labels for components with available mask pixels.

Some component entries have no corresponding mask pixels. These are treated as unverified rather than automatically classified as missing.

## 3. Methodology

### 3.1 Dataset Inspection

The images, mask and JSON mapping were inspected using Python and OpenCV.

The inspection identified:

- Image dimensions and pixel formats.
- Component labels in the CAD mask.
- Component names associated with each label.
- Pixel distribution and connected components for individual labels.

CAD component inventories and visual overlays were generated for both datasets.

### 3.2 Real-Image Alignment

ORB feature detection and matching were used to align the test images with the reference real-world image.

A homography matrix was estimated using RANSAC to compensate for differences in image positioning and perspective.

The real-image alignment produced the following results:

| Test image | Good matches | RANSAC inliers |
|---|---:|---:|
| Test Image 1 | 2,954 | 2,951 |
| Test Image 2 | 2,986 | 2,968 |
| Test Image 3 | 2,928 | 2,923 |

These results indicate strong alignment between the real-world reference and test images.

Direct alignment between the CAD image and the real image was not sufficiently reliable. Therefore, the CAD mask was not directly transferred onto the real images for component-level classification.

### 3.3 Component Presence Detection Prototype

A preliminary detector was implemented for five selected fastener regions.

The approach:

1. Defines regions of interest around selected fastener locations in the reference image.
2. Aligns each test image with the reference image.
3. Extracts ORB features from corresponding regions.
4. Matches local features using a descriptor matcher.
5. Calculates a matching score.
6. Assigns a preliminary status based on the score.

The prototype uses the following thresholds:

- Score greater than or equal to 0.35: `PRESENT`
- Score below 0.08: `MISSING`
- Otherwise: `UNCERTAIN`

These thresholds are preliminary and require further validation against labelled examples.

### 3.4 Visual Validation

The algorithmic predictions were further checked by visually inspecting aligned comparison crops for the selected fastener regions.

Pixel-difference information was also considered as supporting evidence. Since lighting, reflections, shadows and alignment errors can produce differences even when a component is present, pixel differences were not treated as definitive proof of absence.

The original algorithmic predictions were preserved separately from the visually validated results.

## 4. Preliminary Algorithm Results

The original feature-based detector produced the following predictions:

| Test image | Top left | Top right | Center | Bottom left | Bottom right |
|---|---|---|---|---|---|
| Test Image 1 | PRESENT | MISSING | PRESENT | PRESENT | PRESENT |
| Test Image 2 | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |
| Test Image 3 | UNCERTAIN | PRESENT | PRESENT | PRESENT | PRESENT |

## 5. Visually Validated Results

After reviewing the aligned comparison crops, the following results were confirmed:

| Test image | Top left | Top right | Center | Bottom left | Bottom right |
|---|---|---|---|---|---|
| Test Image 1 | PRESENT | MISSING | PRESENT | PRESENT | PRESENT |
| Test Image 2 | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |
| Test Image 3 | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |

**Validation summary:**

- Total inspected positions: 15
- Visually validated present: 14
- Visually validated missing: 1
- Confirmed missing position: Test Image 1, top-right
- Corrected uncertain prediction: Test Image 3, top-left, changed from `UNCERTAIN` to `PRESENT` after visual inspection.

The detailed results are stored in:

`outputs/fastener_detection/validated_fastener_results.csv`

This CSV preserves the original algorithm status, validated status, validation method and validation notes.

## 6. Output Visualizations

The implementation generates:

- CAD component inventories and labelled mask visualizations.
- Aligned test images.
- Difference images between reference and test images.
- Highlighted difference regions.
- Annotated fastener detection images.
- Fastener comparison crops used for visual validation.
- CSV files containing component and detection results.

The generated outputs are stored in the `outputs` directory.

## 7. Limitations

The current implementation has the following limitations:

1. The prototype checks five selected fastener regions rather than all 32 CAD-listed components.
2. Direct CAD-to-real image registration was not successfully established.
3. Matching image dimensions do not guarantee that CAD and real-image coordinates correspond.
4. ORB feature matching can be affected by lighting, reflections, occlusion and changes in viewing angle.
5. The classification thresholds have not been validated using a comprehensive labelled test dataset.
6. Visual validation was performed on the selected comparison crops and does not constitute independent ground-truth validation.
7. The current approach does not independently verify the dimensions and exact positions of every component.

Therefore, the current implementation should be considered a preliminary presence-detection prototype.

## 8. Conclusion

The project establishes an initial computer-vision pipeline for assembly inspection. It performs real-image alignment, local feature matching and preliminary presence classification for selected fastener regions.

Visual review helped resolve an uncertain algorithmic prediction and confirm one missing fastener among the 15 inspected positions.

A complete solution for all CAD-listed components would require reliable CAD-to-real registration, component-level detection, dimensional comparison and validation against labelled assembly images.