import hcdsim
import hcdsim_phylo


def test_hcdsim_import():
    assert hcdsim is not None


def test_extension_import():
    assert hcdsim_phylo.__version__
