"""CoScale: training-free cross-model consensus for monocular metric scale calibration.

Modules
  consensus_scale  focal and depth cues, reliability-weighted fusion (CS)
  invalid_pixels   validity selection (VS) and hole filling (HF)
  pipeline         full CoScale on three cached predictions; cache I/O; selftest
  variants         the nine methods compared in the paper
  local_repair     local repair explored during development (CoScale+LR)
"""
