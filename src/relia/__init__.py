"""relia: honest reliability reports for robot policies."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("relia-robotics")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0.0.0+dev"
