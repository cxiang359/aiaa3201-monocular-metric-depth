> Archived from tag `archive/part3-research-log`. Method names follow the final report (see `part3/coscale/README.md#method-names`); file links refer to that tag's layout.

# Release verification

Frozen method and results were first evaluated in the experiment environment with the configuration recorded in [e12d/frozen_config.json](e12d/frozen_config.json). This public release preserves the original runner bytes, config, reported metrics and case verification record. The model setup, data stager and standalone application command are packaging helpers added for a clean checkout.

CPU verification on Python 3.12 (Windows) passed the frozen CoScale self-test and all five external scoring/staging tests. The public test closes DIODE memory maps before removing its temporary directory. A synthetic 480×640 RGB/cache run produced nine sealed predictions, scored the expected CoScale and H+ metrics, and rendered the standalone blur comparison. The frozen runner SHA-256 matched the original configuration.

Independently aggregated the 26,964 archived Round 5 score rows across 2,225 unique images. The 36 reported main or range-sensitivity aggregate rows matched to within 1e-10. The course sample-selection CSV and its verification JSON preserve the original recorded image-level numbers.

The public release audit does not include a fresh CUDA forward pass. CUDA requirements, measured hardware, asset checks and a one-image command are documented in [REPRODUCE.md](REPRODUCE.md).
