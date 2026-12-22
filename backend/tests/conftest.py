"""Pytest configuration ensuring headless Matplotlib backend across all test modules."""

import matplotlib

matplotlib.use("Agg")
