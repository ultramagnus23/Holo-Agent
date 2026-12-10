"""The vision domain plugin: 2D image measurements for holography.

The holoforge and waveoptics domains compute fields; this domain measures images, which is
what a camera behind a holographic display actually records. It is the first 2D domain in
Holo-Agent and the base for the computer-vision expansion (see docs/LM_AND_VISION_PLAN.md).

Every metric is validated against a case with a known answer (tests/test_vision_metrics.py):
identical images, a known noise level, fully developed speckle (contrast 1) and a cosine
fringe of known period.

Layout:
  metrics.py   image-quality and image-statistics physics, numpy only
  io.py        load a 2D image from an inline array or a .npy / .pgm file on disk
  replay.py    simulated camera captures of a replay, with their parameters (labels)
  learn.py     small image model trained on those simulations, stored as a portable bundle
  tools/       measure_image_quality, analyze_intensity_image, estimate_replay_parameters
"""

from holoagent.domains.vision.tools import (  # noqa: F401  (registration side effects)
    analyze_intensity_image,
    estimate_replay_parameters,
    measure_image_quality,
)
