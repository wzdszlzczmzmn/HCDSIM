import subprocess
import sys


def test_extension_import_is_independent_and_has_no_side_effects(tmp_path):
    script = """
import importlib.abc
import logging
import sys
from pathlib import Path


class RejectHcdsim(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'hcdsim':
            raise AssertionError('Unexpected import of HCDSIM')


sys.meta_path.insert(0, RejectHcdsim())
assert 'hcdsim' not in sys.modules
root = logging.getLogger()
package = logging.getLogger('hcdsim_phylo')
before = [(logger.handlers[:], logger.level, logger.propagate) for logger in (root, package)]

import hcdsim_phylo
import hcdsim_phylo.cli
from hcdsim_phylo.config import SimulationConfig
from hcdsim_phylo.log_config import cleanup_logging, configure_logging
from hcdsim_phylo.paths import initialize_output, save_config
from hcdsim_phylo.simulation import simulate_clone_tree
from hcdsim_phylo.simulation import simulate_clone_tree

assert hcdsim_phylo.__version__
assert SimulationConfig().output.outdir == Path('output')
assert [(logger.handlers, logger.level, logger.propagate) for logger in (root, package)] == before
assert list(Path.cwd().iterdir()) == []
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
