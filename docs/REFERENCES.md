# Scientific References, Standards & Prior Art

FilmDesk Studio separates **linear archival digitization** (14-bit unprofiled sensor RAW, post-merge float32 flat-field, multi-exposure HDR radiance fusion, rigid stitching) from **color rendering** (empirical scanner/film presets vs. measured colorimetric calibration profiles).

This document records the academic papers, industry standards, and open-source projects that inform FilmDesk's physics and calibration roadmap, while explicitly distinguishing **what is currently implemented** from **what is theoretical or planned**.

---

## 1. Academic Literature

### Spectral Dye Modeling & Film Scanner Characterization
1. **R. S. Berns & M. J. Shyu (1994)**, *"Colorimetric Characterization of a Desktop Drum Scanner via Image Modeling,"* Proceedings of the 2nd IS&T/SID Color Imaging Conference (CIC), pp. 41–44.
2. **R. S. Berns & M. J. Shyu (1995)**, *"Colorimetric characterization of a desktop drum scanner using a spectral model,"* *Journal of Electronic Imaging*, Vol. 4, No. 4, pp. 360–372.
   - *Relevance*: Demonstrates why simple empirical 3×3 matrices struggle with broadband sensor sensitivities and overlapping C-41 cyan/magenta/yellow dye absorption bands, motivating spectral Beer–Bouguer / Beer–Lambert modeling and nonlinear regression against measured targets.

### Narrowband & Multispectral Film Digitization
3. **G. Trumpy & B. Flueckiger (2015)**, *"Light Source Criteria for Digitizing Color Films,"* IEEE / *DIASTOR & FilmColors* research program (University of Zurich / ETH Zurich).
   - *Relevance*: Quantifies how broadband white LED backlights cause spectral dye crosstalk and orange-mask dynamic-range compression, and establishes narrowband multi-channel LED illumination as a physical path toward cleaner dye density separation.

### Color Difference Metrology (CIEDE2000)
4. **M. R. Luo, G. Cui & B. Rigg (2001)**, *"The Development of the CIE 2000 Colour-Difference Formula: CIEDE2000,"* *Color Research & Application*, Vol. 26, No. 5, pp. 340–350.
5. **G. Sharma, W. Wu & E. N. Dalal (2005)**, *"The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations,"* *Color Research & Application*, Vol. 30, No. 1, pp. 21–30.
   - *Relevance*: FilmDesk's `filmdesk_engine.color.colorimetry.ciede2000()` is verified directly against the published Sharma et al. (2005) reference test pairs.

---

## 2. Industry Standards & Reference Texts

- **E. J. Giorgianni & T. E. Madden (2008)**, *Digital Color Management: Encoding Solutions* (2nd ed., John Wiley & Sons / IS&T).
  - Foundational treatment of scanner density vs. printing density, channel-independent density, and target-based characterization (LAD / color targets).
- **SMPTE ST 2065-2**: *Academy Printing Density (APD) — Spectral Responsivities, Reference Measurement Device and Spectral Calculation* (ACES).
- **SMPTE ST 2065-3**: *Academy Density Exchange Encoding (ADX) — Encoding Academy Printing Density (APD) Values* (ACES).
- **ISO/CIE 11664-6 (CIE 142-2001)**: *Colorimetry — Part 6: CIEDE2000 Colour-Difference Formula*.
- **Eastman Kodak Company**: *Essential Reference Guide for Filmmakers* & public film technical datasheets (characteristic H&D curves, spectral sensitivity curves, spectral dye density curves).
- **ColorChecker Classic 24-Patch Reference**: Standard D65 sRGB / CIELAB reference values (Macbeth / X-Rite / BabelColor published datasets).

---

## 3. Open-Source Projects & Prior Art

FilmDesk does **not** copy proprietary LUTs or closed-source scanner profiles. We acknowledge the following open-source projects for their public methodology and inspiration:

| Project | Author / Org | License | Relevance to FilmDesk |
| :--- | :--- | :--- | :--- |
| **[agx-emulsion / spektrafilm](https://github.com/andreavolpato/agx-emulsion)** | Andrea Volpato | MIT / Open Source | Datasheet-driven spectral simulation of film emulsions, dye couplers, and optical RA-4 paper printing. |
| **[scanlight](https://github.com/jackw01/scanlight)** | Jack Whittaker | Open Hardware / Open Source | DIY narrowband RGB LED backlight hardware/firmware for camera-scanning color negatives with reduced crosstalk. |
| **[NegPy](https://github.com/marcinz606/NegPy)** | marcinz606 | Open Source | Python negative inversion with trichrome/narrowband support and tunable C-41 crosstalk matrices. |
| **[color-neg-resources](https://github.com/abpy/color-neg-resources)** | Aaron Buchler | Open Source | Linear 32-bit float and ACEScg workflows for color negative inversion. |
| **[colour-science/colour](https://github.com/colour-science/colour)** | Colour Developers | BSD-3-Clause | Bundled `ColorChecker24` Pre/Post-Nov-2014 D50 Lab references & CIE 015:2018 standard illuminant SPDs (`D65`, `D55`, `D50`, `A`, `LED-B1/B3/B5`, `LED-RGB1`). |
| **[rawtoaces-data](https://github.com/AcademySoftwareFoundation/rawtoaces-data)** | Academy Software Foundation (ASWF) | Apache-2.0 | Bundled 52 measured camera spectral sensitivity functions (380–780 nm, 5 nm) powering FilmDesk's `theoretical_prior` spectral unmixing diagnostics. |
| **[Darktable `negadoctor`](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/negadoctor/)** | Darktable Team | GPL-3.0 | Optical density inversion model and explicit unexposed film-base sampling workflow. |
| **[Film-Scan-Converter](https://github.com/kaimonmok/Film-Scan-Converter)** | kaimonmok | Open Source | Camera-scanning linear negative conversion workflow. |

---

## 4. Implementation & Evidence Status

| Capability | Current Status in FilmDesk | Evidence Boundary |
| :--- | :--- | :--- |
| 14-bit linear RAW decode + post-merge float32 flat-field + HDR radiance fusion | **Implemented** | Verified by unit & synthetic regression tests (0% saturation-order error). |
| Full-parameter roll lock (`dmin`, `d_floor`, `slope`, `d_white`, `xdr_anchor`) + `*_recipe.json` | **Implemented** | Verified zero uint16 drift across varying surrounding scene colors. |
| Built-in scanner & 16 film stock presets | **Implemented (Empirical Style Presets)** | Hand-tuned visual starting points; **not** instrument-calibrated reproductions of proprietary scanner hardware. |
| ColorChecker 24-patch calibration (`matrix3x3` / `poly2`) + CIEDE2000 ($\Delta E_{00}$) evaluation | **Implemented (CLI + `density_engine` loader)** | Requires user's real photographed ColorChecker + blank film base on a fixed camera/lens/light setup to generate a measured `.filmdesk_calib.json`. |
| Narrowband RGB / multispectral sequential backlight capture | **Planned (Hardware Phase 3)** | Not yet integrated into capture firmware; future work inspired by Trumpy & Flueckiger (2015) and `jackw01/scanlight`. |
