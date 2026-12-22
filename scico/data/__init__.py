# -*- coding: utf-8 -*-
# Copyright (C) 2021-2026 by SCICO Developers
# All rights reserved. BSD 3-clause License.
# This file is part of the SCICO package. Details of the copyright and
# user license can be found in the 'LICENSE' file distributed with the
# package.

"""Data management functions."""

import sys

from ._blocks import sample_image_blocks, select_image_files, split_sequence
from ._examples import flax_data_path, foam_phantom, kodim23, volume_read
from ._fetch import (
    epfl_deconv_data,
    get_epfl_deconv_data,
    get_ucb_diffusercam_data,
    ucb_diffusercam_data,
)

__all__ = [
    "kodim23",
    "foam_phantom",
    "volume_read",
    "flax_data_path",
    "epfl_deconv_data",
    "get_epfl_deconv_data",
    "ucb_diffusercam_data",
    "get_ucb_diffusercam_data",
    "split_sequence",
    "select_image_files",
    "sample_image_blocks",
]

# Imported items in __all__ appear to originate in top-level functional module
for name in __all__:
    getattr(sys.modules[__name__], name).__module__ = __name__
