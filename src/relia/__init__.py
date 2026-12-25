"""relia: honest reliability reports for robot policies."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("relia-robotics")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0.0.0+dev"

# Modules moved into folders (core/, checks/, sim/, robot/, races/) after 0.1.4. The old flat
# paths (relia.stats, relia.preflight, ...) still import, as the same module object, so code
# written for 0.1.4 and earlier keeps working. New code should use the folder paths.
_MOVED = {
    "core": "stats taxonomy rank store setup axes ui report review gate drift envelope demo "
    "importer check inspect_plugin cards transfer completeness install",
    "checks": "preflight robot_check calibration view_check camera guard demos dataset_stats "
    "server_check server_load video_check sim_view",
    "sim": "so101_sim so101_demo fastsim perturb run pose clips scripted",
    "robot": "lerobot_robot migrate",
    "races": "race race_eval real pick verify",
}
_OLD = {f"relia.{m}": f"relia.{g}.{m}" for g, ms in _MOVED.items() for m in ms.split()}


class _MovedModules:
    """Import hook: `import relia.stats` gives the module at relia.core.stats."""

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name not in _OLD:
            return None
        import importlib.util

        return importlib.util.spec_from_loader(name, cls)

    @staticmethod
    def create_module(spec):
        import importlib

        return importlib.import_module(_OLD[spec.name])

    @staticmethod
    def exec_module(module):
        pass


def _install() -> None:
    import sys

    if not any(f is _MovedModules for f in sys.meta_path):
        sys.meta_path.insert(0, _MovedModules)


_install()
