"""Python-only conjugate noncircular gear generation."""

from .api import (
    generate,
    generate_bevel,
    generate_bevel_from_centrode,
    generate_bevel_from_transmission,
    generate_from_centrode,
    generate_from_transmission,
)
from .bevel import BevelGearPair, TriangleMesh
from .errors import GenerationError, GeneratorNotFoundError, ncgearsError
from .native import native_generator
from .result import GearPair

__all__ = [
    "BevelGearPair",
    "GearPair",
    "GenerationError",
    "GeneratorNotFoundError",
    "TriangleMesh",
    "generate",
    "generate_bevel",
    "generate_bevel_from_centrode",
    "generate_bevel_from_transmission",
    "generate_from_centrode",
    "generate_from_transmission",
    "native_generator",
    "ncgearsError",
]
__version__ = "0.3.1"
