"""Read wheel metadata without importing any code from the artifact."""

from email.parser import Parser
from pathlib import PurePosixPath
import sys
import zipfile


def inspect_wheel(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        for name in names:
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
                raise ValueError("Unsafe wheel member")
        roots = {
            n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")
        }
        if len(roots) != 1:
            raise ValueError("Expected one dist-info directory")
        root = roots.pop()
        required = [root + "/" + n for n in ("METADATA", "WHEEL", "RECORD")]
        if any(n not in names for n in required):
            raise ValueError("Incomplete wheel")
        metadata = Parser().parsestr(archive.read(required[0]).decode("utf-8"))
        wheel = Parser().parsestr(archive.read(required[1]).decode("utf-8"))
        tags = wheel.get_all("Tag", [])
        if not metadata["Name"] or not metadata["Version"] or not tags:
            raise ValueError("Missing wheel metadata")
        return dict(
            name=metadata["Name"],
            version=metadata["Version"],
            tags=tags,
            modules=sorted(n for n in names if n.endswith(".py")),
        )


def smoke_plan(example_names):
    names = list(example_names)
    if (
        not names
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Example names must be distinct nonempty strings")
    return [[sys.executable, "-m", "minidl.examples", n] for n in names]
