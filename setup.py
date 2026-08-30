"""Shim for editable installs with older pip versions.

All configuration is in pyproject.toml. This file exists only because
pip < 21.3 requires setup.py for editable installs (pip install -e).
"""
from setuptools import setup

setup()
