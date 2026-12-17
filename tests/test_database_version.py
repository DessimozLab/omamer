import pytest
import tables
from packaging.version import Version

from omamer import __version__
from omamer.database import Database


def _make_db(path, omamer_version=None):
    with tables.open_file(path, "w") as h5:
        if omamer_version is not None:
            h5.set_node_attr("/", "omamer_version", omamer_version)
    return path


def _open(path):
    db = Database(str(path))
    db.close()


def test_same_version_opens(tmp_path):
    _open(_make_db(tmp_path / "db.h5", __version__))


def test_older_minor_version_warns(tmp_path, caplog):
    v = Version(__version__)
    if v.minor == 0:
        pytest.skip("no older minor version within the current major version")
    _open(_make_db(tmp_path / "db.h5", "{}.{}.0".format(v.major, v.minor - 1)))
    assert "Database version mismatch" in caplog.text


def test_other_major_version_fails(tmp_path):
    v = Version(__version__)
    path = _make_db(tmp_path / "db.h5", "{}.0.0".format(v.major + 1))
    with pytest.raises(RuntimeError, match="major version mismatch"):
        _open(path)


def test_database_without_version_fails_clearly(tmp_path):
    # databases built with OMAmer <= 0.2.3 have no omamer_version attribute
    path = _make_db(tmp_path / "db.h5")
    with pytest.raises(RuntimeError, match="OMAmer <= 0.2.3"):
        _open(path)
