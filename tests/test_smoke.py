import ma685


def test_package_imports():
    assert ma685.__version__
    assert (ma685.REPO_ROOT / "pyproject.toml").exists()
