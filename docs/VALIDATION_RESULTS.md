# Visual Validation and Part-Level Evidence Results

## 1. Objective

Evaluate component presence and changes between the reference assembly image and three real test images using image alignment, feature comparison, CAD mask information, pixel-difference analysis, and manual visual inspection.

The experiments cover:
- Five selected fastener positions across three test images.
- Part-level change analysis for the 32 components listed in the CAD inventory.

## 2. Five-Position Fastener Validation

### Method

1. Align each test image with the reference image using ORB feature matching and homography estimation.
2. Extract corresponding image regions around five selected fastener positions.
3. Evaluate local feature similarity and pixel differences.
4. Visually inspect aligned comparison crops to resolve uncertain or potentially misleading predictions.
5. Preserve both the original algorithmic prediction and the visually validated result.

### Results

| Test image | Top-left | Top-right | Center | Bottom-left | Bottom-right |
|---|---|---|---|---|---|
| BG_00_TestImage.png | PRESENT | MISSING | PRESENT | PRESENT | PRESENT |
| BG_00_TestImage2.png | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |
| BG_00_TestImage3.png | PRESENT | PRESENT | PRESENT | PRESENT | PRESENT |

### Summary

- Total inspected positions: 15
- Visually validated present: 14
- Visually validated missing: 1
- Confirmed missing position: BG_00_TestImage.png, top-right
- Corrected uncertain prediction: BG_00_TestImage3.png, top-left, changed from UNCERTAIN to PRESENT after visual inspection.

### Output

Detailed results:

`outputs/fastener_detection/validated_fastener_results.csv`

The CSV preserves:
- `algorithm_status`: original algorithmic prediction
- `validated_status`: result after visual inspection
- `validation_method`: method used for validation
- `validation_note`: supporting explanation

## 3. CAD-to-Real Manual Alignment

A manual landmark-based alignment experiment was performed to improve the spatial correspondence between the CAD mask and the real reference image.

### Method

1. Select corresponding landmarks in the CAD image and real reference image.
2. Use four housing corners and five front fastener centres as alignment landmarks.
3. Estimate a perspective transformation using the selected correspondences.
4. Warp the CAD mask into the reference image coordinate system.
5. Generate an overlay for visual inspection.

### Alignment Results

The recorded landmark reprojection errors had:
- Mean error: approximately 6.94 pixels.
- Maximum error: approximately 14.34 pixels.

These values describe the fit to the selected alignment landmarks. They do not independently establish accurate alignment for every component.

### Outputs

`outputs/cad_real_alignment/manual_warped_mask.png`

`outputs/cad_real_alignment/manual_alignment_overlay.png`

`outputs/cad_real_alignment/manual_homography.npy`

## 4. Part-Level Change Evidence Analysis

### Objective

Extend the investigation beyond the five selected fastener positions by examining changes within the mapped CAD component regions.

### Method

1. Read the 32-component CAD inventory.
2. Load the manually warped CAD mask.
3. Align each real test image with the reference image.
4. Load the corresponding image-difference mask.
5. Calculate the number and percentage of changed pixels within each mapped component region.
6. Assign an evidence status based on the available mask pixels and detected changes.

Three test images were analyzed, producing:

- Components per test image: 32
- Test images: 3
- Total evidence records: 96

### Evidence Categories

| Evidence status | Meaning |
|---|---|
| NO_DETECTED_CHANGE | No changed pixels detected in the mapped component region |
| CHANGE_REQUIRES_REVIEW | Pixel changes detected; further inspection is needed |
| NO_MASK_PIXELS | No usable pixels available for that component in the original CAD mask |
| NO_WARPED_PIXELS | No usable pixels available in the warped mask region |

These categories describe image evidence, not definitive component-presence decisions.

### High-Change Candidates

Eleven review images were generated for components with a measured change percentage of at least 10%.

| Test image | Component | Change |
|---|---|---:|
| BG_00_TestImage | large_washer_1 | 34.08% |
| BG_00_TestImage | M10_nuts_3 | 29.41% |
| BG_00_TestImage | M8_nuts_6 | 27.08% |
| BG_00_TestImage | M8_nuts_1 | 21.38% |
| BG_00_TestImage | hex nut style 1 gradeab_iso-7_BRep_1.021 | 63.95% |
| BG_00_TestImage2 | large_washer_1 | 35.21% |
| BG_00_TestImage2 | M10_nuts_3 | 29.90% |
| BG_00_TestImage2 | M8_nuts_6 | 22.74% |
| BG_00_TestImage2 | M8_nuts_1 | 13.27% |
| BG_00_TestImage2 | hex nut style 1 gradeab_iso-7_BRep_1.021 | 37.72% |
| BG_00_TestImage3 | hex nut style 1 gradeab_iso-7_BRep_1.017 | 18.00% |

### Visual Review

A contact sheet was generated to compare the reference crop, aligned test crop, and difference mask for the 11 candidates.

The visual review indicated that fasteners were generally still visible in the inspected reference and test regions, including regions with substantial pixel differences.

Ring-shaped and localized differences may be associated with:
- Lighting and shadow variations.
- Specular reflections on metallic surfaces.
- Small positional or alignment differences.
- Changes in surface appearance.

Consequently, these candidates remain classified as requiring review. They have not been automatically classified as missing.

### Outputs

`outputs/part_level_evidence/part_level_change_evidence.csv`

`outputs/part_level_evidence/review_images/`

`outputs/part_level_evidence/review_contact_sheet.png`

## 5. Limitations

1. The five-position fastener experiment validates only five selected locations per test image. It does not establish the presence or absence of every component in the complete CAD inventory.

2. Manual CAD-to-real alignment improves spatial correspondence but does not guarantee accurate mapping of all 32 components.

3. Landmark reprojection errors measure alignment at selected landmarks and do not independently validate every component boundary.

4. Pixel differences can result from lighting, shadows, reflections, surface variations, and small alignment errors. They are supporting evidence rather than definitive proof of a missing component.

5. Components without usable CAD mask pixels are treated as unverified, not absent.

6. The part-level change analysis is an evidence-generation step. Complete automatic classification of all 32 components has not yet been established.

## 6. Conclusion

The five-position fastener validation successfully identified one missing fastener among the 15 inspected positions through feature-based comparison and manual visual inspection.

The additional part-level analysis extended the investigation to 32 CAD-listed components across three test images, generating 96 evidence records and 11 high-change visual-review candidates.

The experiments demonstrate a combined approach using image alignment, CAD mask information, pixel-difference analysis, and manual validation.

The results preserve the distinction between automated evidence and visually confirmed decisions, avoiding unsupported missing-part classifications.