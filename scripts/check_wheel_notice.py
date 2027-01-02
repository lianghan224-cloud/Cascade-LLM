"""Check the installed project wheel and its notice against the exact CI checkout."""
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not sys.flags.isolated or len(sys.argv) != 2:
        raise SystemExit("use python -IB scripts/check_wheel_notice.py path/to/project.whl")
    whl = Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0, str(ROOT))
    from tools import DISTRIBUTION_NAME
    from tools.t08_dependencies import build_inventory
    from tools.t08_deployment import wheel_name

    installed = distribution(DISTRIBUTION_NAME)
    wheel_name({"wheel": whl.name})
    if whl.name != DISTRIBUTION_NAME.replace("-", "_") + "-" + installed.version + "-py3-none-any.whl":
        raise ValueError("installed version and wheel filename differ")

    expected = (ROOT / "NOTICE").read_bytes()
    with tempfile.TemporaryDirectory() as td:
        archive = Path(td) / "source.zip"
        subprocess.run(["git", "archive", "--format=zip", "-o", archive, "HEAD"],
                       cwd=ROOT, check=True)
        inventory = build_inventory(archive, whl)
    with zipfile.ZipFile(whl) as wheel:
        name, = [n for n in wheel.namelist() if n.endswith(".dist-info/NOTICE")]
        if wheel.read(name) != expected:
            raise ValueError("checkout and wheel notices differ")
        metadata = name.removesuffix("NOTICE") + "METADATA"
        for entry in (name, metadata):
            path = Path(installed.locate_file(entry))
            if (not path.resolve().is_relative_to(Path(sys.prefix).resolve())
                    or path.is_symlink() or path.read_bytes() != wheel.read(entry)):
                raise ValueError("installed file drift: " + entry)
    if installed.metadata.get_all("License-File") != ["NOTICE"]:
        raise ValueError("missing or duplicate installed notice")
    print("Verified project wheel, installed metadata and NOTICE", inventory["wheel"])


if __name__ == "__main__":
    main()
