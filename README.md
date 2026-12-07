# CAD-Based Assembly Inspection Using Computer Vision

## 1. Project Overview

This project explores automated inspection of physical assemblies using computer vision and CAD-related reference data.

The objectives are:
- Identify potentially missing components in physical assembly images.
- Compare test images against a reference image.
- Visualize CAD component masks and component inventories.
- Analyze pixel-level changes within CAD component regions.
- Propose an architecture for verifying component positions and dimensions against CAD.

The implementation uses Python, OpenCV, NumPy and Matplotlib.

## 2. Dataset

The project contains two datasets:
- `data/main/`
- `data/testcase2/`

The datasets include CAD-related images, segmentation masks, JSON component mappings and reference assembly images.

## 3. Problem 1: Component Presence Inspection

### 3.1 CAD Component Analysis

The CAD component analyzer:
1. Reads component information from JSON.
2. Extracts component labels from the segmentation mask.
3. Calculates component pixel counts and bounding boxes.
4. Generates colored component masks and visual overlays.
5. Creates component inventory CSV files.

The analysis covers both datasets.

**Important:** A component with no mask pixels is marked `NO_MASK_PIXELS` or unverified. It is not automatically considered physically absent.

### 3.2 Real Image Comparison

The real-image comparison workflow:
1. Detects ORB keypoints and descriptors.
2. Matches features between reference and test images.
3. Estimates a homography using RANSAC.
4. Aligns test images with the reference image.
5. Calculates image differences and highlights changed regions.

### 3.3 Fastener Detection

The current prototype evaluates five predefined fastener regions:
- Top-left
- Top-right
- Center
- Bottom-left
- Bottom-right

It uses local ORB feature similarity to produce preliminary classifications:
- `PRESENT`
- `MISSING`
- `UNCERTAIN`

Pixel differences provide additional supporting evidence.

### 3.4 Visual Validation Results

The five selected positions were reviewed across three test images.

| Test image | Top-left | Top-right | Center | Bottom-left | Bottom-right |
|---|---|---|---|---|---|
| TestImage | PRESENT | MISSING | PRESENT | PRESENT | PRESENT |
| TestImage2 | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |
| TestImage3 | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |

**Summary:**
- Total inspected positions: 15
- Visually validated present: 14
- Visually validated missing: 1
- Confirmed missing: TestImage, top-right
- Corrected uncertain prediction: TestImage3, top-left, changed to PRESENT after visual inspection.

Original algorithmic predictions and visually validated results are stored separately in:

`outputs/fastener_detection/validated_fastener_results.csv`

Detailed results are documented in:

`docs/VALIDATION_RESULTS.md`

**Scope:** These results cover five selected fastener positions in three test images. They do not represent complete automated verification of every CAD-listed component.

### 3.5 Manual CAD-to-Real Alignment

A manual landmark-based alignment experiment was implemented to improve the spatial correspondence between CAD mask information and the real reference image.

The process:
1. Select four housing corners and five front fastener centres in the CAD image.
2. Select their corresponding locations in the real reference image.
3. Estimate a perspective transformation using the nine corresponding landmarks.
4. Warp the CAD mask into the real reference image coordinate system.
5. Generate an overlay for visual inspection.

The recorded landmark reprojection errors were:
- Mean error: approximately 6.94 pixels.
- Maximum error: approximately 14.34 pixels.

These measurements describe the fit at the selected landmarks and do not guarantee accurate mapping of every component.

### 3.6 Part-Level Change Evidence Analysis

An additional analysis was implemented to investigate pixel changes within the mapped regions of the 32 CAD-listed components.

The workflow:
1. Reads the component inventory and stencil labels.
2. Loads the manually warped CAD mask.
3. Uses aligned real test images and their difference masks.
4. Measures changed pixels within each component region.
5. Calculates the percentage of changed pixels.
6. Assigns an evidence status for further interpretation.

Three test images were analyzed, producing:
- 32 CAD-listed components per test image.
- 3 test images.
- 96 total evidence records.

Evidence categories:

| Status | Meaning |
|---|---|
| `NO_DETECTED_CHANGE` | No changed pixels detected in the mapped region |
| `CHANGE_REQUIRES_REVIEW` | Pixel changes detected; further inspection is required |
| `NO_MASK_PIXELS` | No usable pixels available in the original CAD mask |
| `NO_WARPED_PIXELS` | No usable pixels available in the warped mask |

Eleven high-change candidates with at least 10% pixel change were selected for visual review.

A contact sheet was generated to compare:
- Reference component crops.
- Aligned test-image crops with component contours.
- Corresponding difference masks.

Visual inspection showed that fasteners were generally still visible in the inspected regions, even where substantial pixel differences were detected.

Therefore, high pixel-change percentages are treated as review indicators rather than automatic missing-part classifications.

**Important:** This analysis generates component-level change evidence. Complete automatic presence/absence classification of all 32 components has not yet been established.

Detailed evidence is available in:

`outputs/part_level_evidence/part_level_change_evidence.csv`

Visual review images are available in:

`outputs/part_level_evidence/review_images/`

Contact sheet:

`outputs/part_level_evidence/review_contact_sheet.png`

## 4. Problem 2: Position and Dimension Verification

A proposed extension is to compare physical component locations and dimensions against CAD geometry.

The proposed architecture includes:
1. Camera calibration and image preprocessing.
2. CAD geometry extraction.
3. CAD-to-real image registration.
4. Component detection and segmentation.
5. Position and dimension measurement.
6. Tolerance-based comparison.
7. Inspection reports with confidence scores and uncertain cases.

The detailed proposed architecture is documented in:

`docs/Problem2_Architecture.md`

## 5. Technologies Used

- Python 3.10 or later
- OpenCV
- NumPy
- Matplotlib
- ORB feature detection
- RANSAC homography estimation
- Perspective transformation
- Image processing and contour analysis
- Pixel-difference analysis

## 6. Project Structure

```text
Vizexperts/
├── data/
│   ├── main/
│   └── testcase2/
├── src/
│   ├── cad_component_analyzer.py
│   ├── create_component_legend.py
│   ├── fastener_detector.py
│   ├── combined_fastener_evidence.py
│   ├── create_validated_results.py
│   ├── manual_alignment.py
│   ├── part_level_change_evidence.py
│   ├── create_part_review_images.py
│   ├── create_review_contact_sheet.py
│   └── other analysis and visualization scripts
├── outputs/
│   ├── component_analysis/
│   ├── fastener_detection/
│   ├── real_comparison/
│   ├── cad_real_alignment/
│   └── part_level_evidence/
├── docs/
│   ├── Problem1_Report.md
│   ├── Problem2_Architecture.md
│   └── VALIDATION_RESULTS.md
├── requirements.txt
└── README.md
```

## 7. Installation

Python 3.10 or later is recommended.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## 8. Running the Project

Run commands from the project root directory.

Fastener detection:

```powershell
python src/fastener_detector.py
```

Combined fastener evidence:

```powershell
python src/combined_fastener_evidence.py
```

Generate visually validated results:

```powershell
python src/create_validated_results.py
```

CAD component analysis:

```powershell
python src/cad_component_analyzer.py
```

Generate component legends:

```powershell
python src/create_component_legend.py
```

Generate manual CAD-to-real alignment:

```powershell
python src/manual_alignment.py
```

Generate part-level change evidence:

```powershell
python src/part_level_change_evidence.py
```

Generate part-level visual review images:

```powershell
python src/create_part_review_images.py
```

Generate the visual review contact sheet:

```powershell
python src/create_review_contact_sheet.py
```

The scripts generate results under `outputs/`.

**Note:** The manual alignment script requires interactive landmark selection.

## 9. Important Outputs

### Fastener Detection

- `outputs/fastener_detection/detection_results.csv`
- `outputs/fastener_detection/combined_evidence.csv`
- `outputs/fastener_detection/validated_fastener_results.csv`
- `outputs/fastener_detection/inspection_visuals/`

### CAD Component Analysis

- `outputs/component_analysis/main/`
- `outputs/component_analysis/testcase2/`

### Real Image Comparison

- `outputs/real_comparison/`

### CAD-to-Real Alignment

- `outputs/cad_real_alignment/manual_warped_mask.png`
- `outputs/cad_real_alignment/manual_alignment_overlay.png`
- `outputs/cad_real_alignment/manual_homography.npy`

### Part-Level Evidence

- `outputs/part_level_evidence/part_level_change_evidence.csv`
- `outputs/part_level_evidence/review_images/`
- `outputs/part_level_evidence/review_contact_sheet.png`

### Documentation

- `docs/Problem1_Report.md`
- `docs/Problem2_Architecture.md`
- `docs/VALIDATION_RESULTS.md`

## 10. Limitations

1. The current fastener detector checks five predefined regions rather than all CAD-listed components.
2. Region coordinates are predefined.
3. Lighting, shadows, reflections and occlusion can affect image comparisons.
4. Pixel differences are supporting evidence, not definitive proof of absence.
5. Manual CAD-to-real alignment improves spatial correspondence but does not guarantee accurate mapping of every component.
6. Landmark reprojection errors do not independently validate every component boundary.
7. Components without usable mask pixels remain unverified.
8. Complete position and dimension verification remains a proposed extension.
9. Complete automatic presence/absence classification of all 32 components has not yet been established.

## 11. Conclusion

The project implements a computer-vision prototype combining CAD component-mask analysis, real-image alignment, local feature comparison, pixel-difference analysis and visual validation.

The experiments identified one visually confirmed missing fastener among 15 inspected positions.

An additional part-level analysis generated 96 evidence records across three test images and selected 11 high-change candidates for visual review.

A proposed architecture for more complete CAD-based component inspection is also documented.

The project distinguishes automated evidence from visually confirmed decisions and retains uncertain cases for further inspection.