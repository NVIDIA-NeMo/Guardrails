# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Load application manifests discovered in trusted configuration directories."""

from collections.abc import Sequence
from pathlib import Path

from nemoguardrails.manifests.catalog import BUILTIN_RAILS_PATH, RailCatalog, RailManifestRecord
from nemoguardrails.manifests.manifest import RailDirection, RailManifest
from nemoguardrails.manifests.registry import default_rail_catalog
from nemoguardrails.utils import is_ignored_by_railsignore, load_config_module


class LocalManifestLoader:
    """Collect paths across config imports before executing each declared manifest once."""

    def __init__(self) -> None:
        self.files: dict[Path, None] = {}
        self.config_roots: dict[Path, None] = {}

    def add_file(self, path: Path, directory: Path) -> None:
        file = path.resolve()
        if not file.is_relative_to(directory):
            raise ValueError(f"Manifest {file} is outside {directory}")
        # Colang can import a shipped rail directory. Its manifest is already in the built-in catalog.
        if not file.is_relative_to(BUILTIN_RAILS_PATH):
            self.files[file] = None

    def collect(self, raw: dict, source: Path, root: Path, ignore_patterns: set[str]) -> None:
        directories = raw.get("rail_manifest_dirs", [])
        if not isinstance(directories, list):
            raise ValueError(f"{source}: rail_manifest_dirs must be a list of relative directories")
        for entry in directories:
            if not isinstance(entry, str) or not entry.strip() or Path(entry).is_absolute():
                raise ValueError(f"{source}: expected a relative manifest directory, got {entry!r}")
            directory = (source.parent / entry).resolve()
            if not directory.is_relative_to(root.resolve()) or not directory.is_dir():
                raise ValueError(f"{source}: manifest directory {entry!r} must exist inside {root}")
            candidates = [directory / "rail.py", *sorted(directory.glob("*/rail.py"))]
            files = [file for file in candidates if file.is_file()]
            if not files:
                raise ValueError(f"{source}: no rail.py manifests in {directory}")
            for file in files:
                if not is_ignored_by_railsignore(file.name, ignore_patterns):
                    self.add_file(file, directory)

    def load(self) -> tuple[RailManifestRecord, ...]:
        records = []
        for path in self.files:
            try:
                manifest = getattr(load_config_module(path), "RAIL", None)
            except Exception as exc:
                raise ValueError(f"Failed to load rail manifest {path}") from exc
            if not isinstance(manifest, RailManifest):
                raise ValueError(f"{path} must define RAIL as a RailManifest")
            records.append(RailManifestRecord(manifest.model_copy(update={"origin": str(path)}), str(path)))
        return tuple(records)


class LocalRailManifests:
    """Validated manifest metadata shared by engines using this configuration."""

    def __init__(
        self, file_records: tuple[RailManifestRecord, ...], rail_manifests: Sequence[RailManifest] = ()
    ) -> None:
        self.file_records = file_records
        self.rail_manifests = tuple(rail_manifests)
        records = list(file_records)
        for index, manifest in enumerate(self.rail_manifests):
            if not isinstance(manifest, RailManifest):
                raise TypeError(f"rail_manifests[{index}] must be a RailManifest, got {type(manifest).__name__}")
            records.append(RailManifestRecord(manifest, f"rail_manifests[{index}]"))
        for record in records:
            for surface in record.manifest.surfaces:
                if surface.direction not in (
                    RailDirection.INPUT,
                    RailDirection.OUTPUT,
                    RailDirection.TOOL_CALL,
                    RailDirection.TOOL_RESULT,
                ):
                    raise ValueError(f"{record.source}: unsupported local rail direction {surface.direction.value!r}")
        self.records = tuple(records)
        self.catalog = RailCatalog((*default_rail_catalog().records.values(), *self.records))
        self.surfaces = {
            (surface.direction, surface.name): surface for record in records for surface in record.manifest.surfaces
        }
