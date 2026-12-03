# Notice: licences of this package

This package is released under the BSD 3-Clause License (file `LICENSE`).

## Code derived from Squidiff

Part of this package is the Squidiff code of He et al. (https://github.com/siyuh/Squidiff), or is derived from it:

- `02_training/Squidiff_package/`: the Squidiff package (model code), with the changes made for this study;
- `02_training/train_squidiff.py` and `03_evaluation/sample_squidiff.py`: the training entry point and the
  sampler, adapted from the Squidiff files of the same names;
- `05_figures/gbm_seeds/Squidiff_gbm_changes.patch`: a patch against Squidiff, which quotes lines of it.

Squidiff is distributed under the BSD 3-Clause License. Its licence file is reproduced unchanged in
`LICENSE_Squidiff.txt`, as that licence requires. (The file is copied exactly as it stands in the Squidiff
repository at commit abdfc27d84947dcccd745d1067c0840a41d32eb8; the marker lines `<<<<<<<`, `=======` and
`>>>>>>>` and the two copyright lines are part of that original file.)

## Everything else

All other files (data preparation, evaluation, scoring, figures, tables, tests and records) were written for this
study and are covered by `LICENSE`.

## Software that is used but not included

Python and R packages that the scripts import (for example scanpy, PyTorch, scikit-learn, and the
RNAFingerprinting R package) are not part of this package and keep their own licences. `00_environment/` lists the
versions that were used.
