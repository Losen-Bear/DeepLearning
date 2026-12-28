"""Import frozen dependencies without substituting the selected task."""
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys
import zipfile


class _FrozenLoader(importlib.abc.Loader):
    def __init__(self, bank, member):
        self.bank = bank
        self.member = member

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        with zipfile.ZipFile(self.bank) as archive:
            source = archive.read(self.member).decode("utf-8")
        module.__file__ = f"{self.bank}!/{self.member}"
        exec(compile(source, module.__file__, "exec"), module.__dict__)


class FrozenDependencies(importlib.abc.MetaPathFinder):
    def __init__(self, root, group):
        self.group = group
        self.bank = Path(root) / "course_support" / "frozen_dependencies.zip"
        manifest = json.loads((Path(root) / "course_support" / "task_manifest.json").read_text(encoding="utf-8"))
        self.prefixes = [(prefix, owner) for owner, task in manifest.items() for prefix in task["module_prefixes"]]
        with zipfile.ZipFile(self.bank) as archive:
            self.members = set(archive.namelist())

    def owner_of(self, name):
        for prefix, owner in self.prefixes:
            if name == prefix or name.startswith(prefix + "."):
                return owner
        return None

    def find_spec(self, fullname, path=None, target=None):
        owner = self.owner_of(fullname)
        if owner is None or owner == self.group:
            return None
        member = fullname.replace(".", "/")
        package = member + "/__init__.py"
        is_package = package in self.members
        member = package if is_package else member + ".py"
        if member not in self.members:
            raise ImportError(f"Frozen dependency missing: {fullname}")
        return importlib.util.spec_from_loader(fullname, _FrozenLoader(self.bank, member), is_package=is_package)

    def install(self):
        for name in list(sys.modules):
            if self.owner_of(name) is not None:
                del sys.modules[name]
        sys.meta_path.insert(0, self)

    def close(self):
        if self in sys.meta_path:
            sys.meta_path.remove(self)
