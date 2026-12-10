"""Invalid-pixel handling: validity selection (VS) and cross-model hole filling (HF).

A pixel is invalid when it is outside the model mask, non-finite or not positive.
Depth Pro 2-H+ sometimes returns +inf where the true depth is finite; no scale factor
can repair such pixels, so they are handled here after Consensus Scale.
"""
import numpy as np


def valid(depth, mask):
    """Boolean map of usable depth: inside the mask, finite and positive."""
    return np.asarray(mask, dtype=bool) & np.isfinite(depth) & (depth > 0)


def select_and_fill(hplus, hplus_valid, student, student_valid, scaled):
    """Validity selection followed by hole filling.

    VS: switch the whole image to MA-Student only if it has strictly fewer invalid
        pixels than the scaled DP2-H+ map; ties keep the scaled map.
    HF: fill the invalid pixels of the selected map from the other model
        (MA-Student for the scaled map, the *unscaled* DP2-H+ for the Student map).
        Pixels invalid in both stay as they are.

    Returns (depth, valid_mask, filled_mask, used_student, scaled_valid).
    """
    scaled_valid = valid(scaled, hplus_valid)
    use_student = np.count_nonzero(~student_valid) < np.count_nonzero(~scaled_valid)
    if use_student:
        main, good, aux, aux_good = student, student_valid, hplus, hplus_valid
    else:
        main, good, aux, aux_good = scaled, scaled_valid, student, student_valid
    filled = ~good & aux_good
    return np.where(filled, aux, main), good | filled, filled, use_student, scaled_valid
