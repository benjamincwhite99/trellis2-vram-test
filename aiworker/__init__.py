"""aiworker — geometry-only AI reconstruction worker (video/photos -> printable STL).

Independent subsystem: shares no imports with the photogrammetry pipeline
(shared helpers are lifted/vendored; see tests/test_import_hygiene.py).
"""

__version__ = "0.1.0"
