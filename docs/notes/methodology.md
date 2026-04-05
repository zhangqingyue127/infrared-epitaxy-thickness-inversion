# Methodology

## 1. Physical background
The project studies epitaxial thickness inversion from infrared reflectance spectra. The core observables are wavenumber (`WN`) and reflectance (`Ref`), which are converted into wavelength-domain signals for optical modeling.

## 2. Data cleaning
The preprocessing stage:
- interpolates missing `WN`;
- fills missing `Ref` using KNN-style local averaging;
- removes non-physical samples (`WN <= 0`, `Ref < 0`, `Ref > 100`);
- visualizes and compares statistics before and after cleaning.

## 3. Double-beam model
A simplified interference model is built from:
- Snell's law
- Fresnel reflection coefficients
- Stokes relations
- phase accumulation through the epitaxial layer

This model supports local parameter inversion of thickness and refractive indices.

## 4. Segmented fitting
Instead of global fitting, the spectrum is:
1. smoothed,
2. split by detected peaks and troughs,
3. fitted segment by segment,
4. aggregated by weighted averaging.

This reduces instability caused by refractive-index dispersion over long wavelength ranges.

## 5. Multi-beam modeling
For silicon spectra, strong internal reflections require a multi-beam / TMM-like model. Dispersion is introduced with a Sellmeier-style formulation.

## 6. Adaptive correction
For corrected SiC fitting, the model is selected by fringe contrast:
- high contrast -> multi-beam / TMM-like model
- low contrast -> simpler double-beam model

## 7. Evaluation metrics
The project evaluates both local and global fit quality with:
- `R²`
- `RMS`
- `MSE`
