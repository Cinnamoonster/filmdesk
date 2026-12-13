# Third-Party Data & Licenses

FilmDesk Studio itself is released under the [MIT License](LICENSE).
The reference datasets bundled under `engine/filmdesk_engine/data/` are redistributed under their respective permissive open-source licenses with full attribution below.

---

## 1. Camera Spectral Sensitivity Datasets (`camera_ssfs_380_780_5.json`)

- **Upstream Repository**: [AcademySoftwareFoundation/rawtoaces-data](https://github.com/AcademySoftwareFoundation/rawtoaces-data)
- **License**: **Apache License 2.0** (verified on all 52 bundled camera JSON files)
- **Contents**: 52 measured camera RGB spectral sensitivity functions spanning 380–780 nm at 5 nm intervals (Canon, Nikon, Sony, Fujifilm, Hasselblad, Panasonic, ARRI, Insta360), preserving original `manufacturer`, `model`, `document_creator`, and `measurement_equipment` metadata.

---

## 2. ColorChecker 24 Reference Tables & CIE 15:2018 Standard Illuminants (`colorcheckers.json`, `illuminants_380_780_5.json`)

- **Upstream Repository**: [colour-science/colour](https://github.com/colour-science/colour)
- **Copyright**: Copyright 2013 Colour Developers
- **License**: **BSD-3-Clause License**
- **Contents**:
  - `ColorChecker24 - After November 2014` & `ColorChecker24 - Before November 2014` D50 xyY chromaticity coordinates (derived from X-Rite / BabelColor published measurements).
  - CIE 15:2018 standard illuminant spectral power distributions (`D65`, `D55`, `D50`, `A`, `LED-B1`, `LED-B3`, `LED-B5`, `LED-RGB1`) sampled on 380–780 nm at 5 nm intervals.

```text
Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.
```
