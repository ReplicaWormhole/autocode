"""Evidence-gated local scientific-search primitives."""

from .canonical import canonicalize_task
from .models import TaskSpec

__all__ = ["TaskSpec", "canonicalize_task"]
