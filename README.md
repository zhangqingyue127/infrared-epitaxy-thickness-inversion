# Infrared Interference Epitaxial Thickness Inversion

A GitHub-ready mathematical-modeling project on **non-destructive epitaxial layer thickness inversion** using **infrared interference spectra**.

This repository reorganizes a National Undergraduate Mathematical Contest in Modeling style project around **SiC / silicon epitaxial-layer thickness estimation**, including physical modeling, segmented fitting, multi-beam interference analysis, and adaptive correction.

## Highlights

- **Physics-grounded modeling** based on Snell's law, Fresnel coefficients, and Stokes relations
- **Segmented nonlinear least-squares fitting** instead of unstable global fitting
- **Multi-beam interference analysis** for silicon spectra
- **Adaptive hybrid modeling** to correct multi-beam effects in SiC spectra
- **Python implementation** for preprocessing, fitting, visualization, and result export

## Problem Structure

### Q1. Double-beam interference model
Build a thickness-inversion model under the assumption that only one reflected beam pair dominates.

### Q2. SiC segmented fitting
Use peak/trough detection and segmented nonlinear fitting on attachments 1 and 2 to estimate:
- epitaxial thickness
- epitaxial refractive index
- substrate refractive index
- fit reliability metrics

### Q3(1). Multi-beam interference conditions
Derive the necessary conditions for significant multi-beam interference and analyze its impact on inversion accuracy.

### Q3(2). Silicon multi-beam fitting
Judge whether multi-beam interference exists in silicon samples (attachments 3 and 4), then fit the spectra with a multi-beam / TMM-style model.

### Q3(3). SiC adaptive correction
Assume SiC data may also contain multi-beam effects, and correct them with a segment-wise adaptive strategy:
- high-contrast segments -> multi-beam / TMM-like model
- low-contrast segments -> double-beam model

## Method Pipeline

1. **Data preprocessing**
   - interpolate missing wavenumbers
   - fill missing reflectance values with KNN averaging
   - remove physically invalid points
   - compare statistics before and after cleaning

2. **Spectrum segmentation**
   - smooth the spectrum with Savitzky–Golay filtering
   - detect peaks and troughs
   - split the spectrum into physically meaningful local segments

3. **Local fitting**
   - fit parameters per segment with bounded nonlinear least squares
   - evaluate each segment with `R²`, `RMS`, and `MSE`

4. **Weighted aggregation**
   - aggregate segment-level results by wavelength-span weights

5. **Adaptive model switching**
   - switch between simple and multi-beam models according to fringe contrast

## Key Results

### SiC results (Q2)
- Attachment 1 thickness: **5.1336 μm**
- Attachment 2 thickness: **5.0405 μm**
- Average thickness: **5.0871 μm**
- Average fit quality: **R² = 0.7800**

### Silicon results (Q3-2)
- Multi-beam-significant segment ratio:
  - Attachment 3: **81.131%**
  - Attachment 4: **76.635%**
- Thickness estimates:
  - Attachment 3: **4.3107 μm**
  - Attachment 4: **4.2282 μm**
- Average thickness: **4.2695 μm**
- Average fit quality: **R² = 0.4746**

### Corrected SiC results (Q3-3)
- Multi-beam-significant segment ratio:
  - Attachment 1: **37.084%**
  - Attachment 2: **42.899%**
- Corrected thickness estimates:
  - Attachment 1: **5.3457 μm**
  - Attachment 2: **5.3412 μm**
- Corrected fit quality:
  - Attachment 1: **R² = 0.9465**
  - Attachment 2: **R² = 0.9338**

## Repository Structure

```text
infrared-epitaxy-thickness-inversion/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ data/
│  └─ README.md
├─ docs/
│  ├─ archive/
│  │  ├─ final_paper.pdf
│  │  ├─ preprocessing_notes.docx
│  │  ├─ q2_notes.docx
│  │  ├─ q3_dual_beam_baseline.docx
│  │  ├─ q3_multibeam.docx
│  │  ├─ q3_hybrid_for_silicon.docx
│  │  └─ q3_hybrid_for_sic.docx
│  └─ notes/
│     ├─ project_summary_zh.md
│     ├─ methodology.md
│     ├─ key_results.md
│     └─ source_mapping.md
├─ src/
│  ├─ preprocess_spectra.py
│  ├─ q2_sic_segment_fit.py
│  ├─ q3_silicon_dual_beam_baseline.py
│  ├─ q3_silicon_multibeam_tmm.py
│  ├─ q3_silicon_adaptive_hybrid.py
│  └─ q3_sic_adaptive_correction.py
└─ results/
   └─ README.md
```

## Environment

Python 3.10+ recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Expected Data Files

The uploaded materials reference these spreadsheets during execution:

- `附件1.xlsx`, `附件2.xlsx`, `附件3.xlsx`, `附件4.xlsx`
- `附件1_processed.xlsx`, `附件2_processed.xlsx`, `附件3_processed.xlsx`, `附件4_processed.xlsx`

They were referenced in the report and supplementary scripts, but **were not uploaded in this conversation**, so this package does not include them.

## Run Order

```bash
python src/preprocess_spectra.py
python src/q2_sic_segment_fit.py
python src/q3_silicon_dual_beam_baseline.py
python src/q3_silicon_multibeam_tmm.py
python src/q3_silicon_adaptive_hybrid.py
python src/q3_sic_adaptive_correction.py
```

## Notes

This repository is a reconstructed GitHub project based on the uploaded report and supporting documents.
It is intended for:
- mathematical modeling contest project showcase
- research and portfolio archiving
- supporting materials for graduate applications

## License

For academic portfolio and non-commercial use.
