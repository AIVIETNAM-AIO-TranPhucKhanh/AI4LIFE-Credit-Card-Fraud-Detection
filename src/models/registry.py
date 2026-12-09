"""Immutable bundles in an operator-controlled local directory. Joblib requires trust."""

import copy
import hashlib
import hmac
import json
import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import RLock

import joblib

from src.features.native import (
    RAW_FIELDS,
    SPARKOV_COLD_PROFILE,
    SPARKOV_HISTORY_PROFILE,
)

DEFAULT_REGISTRY = "artifacts/core-v0.1.1/registry"
SOURCE_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def _frozen_models():
    document = json.loads(
        (SOURCE_ROOT / "config/frozen-release.json").read_text(encoding="utf-8")
    )
    return {
        (item["dataset"], item["model_version"]): item for item in document["models"]
    }


def open_registry(root=None, *, frozen=None):
    """Resolve operator settings consistently for CLI and API."""
    if frozen is None:
        mode = os.getenv("AI4LIFE_FROZEN_RELEASE", "0")
        if mode not in ("0", "1"):
            raise BundleError("AI4LIFE_FROZEN_RELEASE must be 0 or 1")
        frozen = mode == "1"
    if root is None:
        root = os.getenv("AI4LIFE_REGISTRY")
    if root is None and frozen:
        raise BundleError(
            "An explicit registry path is required for the frozen release"
        )
    return Registry(
        root if root is not None else SOURCE_ROOT / DEFAULT_REGISTRY, frozen=frozen
    )


class ModelUnavailable(KeyError):
    """The requested model or dataset default is absent."""


class BundleError(ValueError):
    """Integrity, compatibility or metadata validation failed."""


def _token(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value
    ):
        raise BundleError("Invalid registry identifier")
    return value


def _validate(meta, dataset, version):
    required = {
        "raw_fields",
        "feature_names",
        "model_name",
        "threshold",
        "score_semantics",
        "training_config",
        "evaluation",
        "environment",
        "data_fingerprint",
    }
    if not isinstance(meta, dict) or not required.issubset(meta):
        raise BundleError("Incomplete bundle metadata")
    profiles = {f"{dataset}-native-v1"}
    if dataset == "sparkov":
        profiles.update((SPARKOV_COLD_PROFILE, SPARKOV_HISTORY_PROFILE))
    if (
        dataset not in RAW_FIELDS
        or meta.get("dataset") != dataset
        or meta.get("model_version") != version
        or meta.get("schema_version") != "1"
        or meta.get("feature_profile") not in profiles
        or meta["raw_fields"] != RAW_FIELDS[dataset]
    ):
        raise BundleError("Incompatible dataset, version or raw feature contract")
    _token(meta["model_name"])
    names = meta["feature_names"]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(x, str) and x for x in names)
        or len(names) != len(set(names))
    ):
        raise BundleError("Invalid estimator feature names")
    t = meta["threshold"]
    if type(t) not in (float, int) or not 0 <= t <= math.nextafter(1.0, math.inf):
        raise BundleError("Invalid risk threshold")
    if not re.fullmatch("[a-f0-9]{64}", str(meta["data_fingerprint"])):
        raise BundleError("Missing SHA-256 of training source")
    if not all(
        isinstance(meta[k], dict)
        for k in ("environment", "evaluation", "training_config")
    ):
        raise BundleError("Invalid evaluation, configuration or environment metadata")


def _estimator_matches(estimator, names):
    if not callable(getattr(estimator, "predict_proba", None)) or list(
        getattr(estimator, "classes_", ())
    ) != [0, 1]:
        raise BundleError("Expected a fitted binary scoring model")
    expected = getattr(estimator, "feature_names_in_", None)
    if expected is None:
        expected = getattr(estimator, "feature_names_", None)
    if expected is not None and list(expected) != names:
        raise BundleError("Fitted estimator has different feature order")
    width = getattr(estimator, "n_features_in_", len(names))
    # CatBoost 1.2.x can restore a zero sklearn width while retaining its native feature names.
    if width == 0 and expected is not None and list(expected) == names:
        return
    if width is not None and width != len(names):
        raise BundleError("Fitted estimator has different feature count")


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _regular(path):
    if path.is_symlink() or not path.is_file():
        raise BundleError("Bundle file is missing or is not a regular file")
    return path


def _identity(path):
    stat = _regular(path).stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Registry:
    def __init__(self, root, *, frozen=False):
        self.frozen = frozen
        self.root = Path(root).resolve()
        self._cache = {}
        self._lock = RLock()

    def _directory(self, dataset):
        _token(dataset)
        if dataset not in RAW_FIELDS:
            raise ModelUnavailable(dataset)
        path = self.root / dataset
        if path.is_symlink():
            raise BundleError("Invalid dataset directory")
        return path

    def _default(self, dataset, *, cold=False):
        pointer = self._directory(dataset) / (
            "default-cold.txt" if cold else "default.txt"
        )
        if not pointer.exists():
            return None
        return _token(_regular(pointer).read_text(encoding="utf-8").strip())

    def require_writable(self, dataset, version=None):
        release_ids = _frozen_models()
        if (
            self.frozen
            or (dataset, version) in release_ids
            or any(os.path.lexists(self.root / ds / ver) for ds, ver in release_ids)
        ):
            raise BundleError(
                "The frozen release registry and model versions are read-only"
            )

    def publish(self, metadata, estimator, *, default=False):
        meta = dict(metadata)
        dataset = _token(meta.get("dataset"))
        version = _token(meta.get("model_version"))
        self.require_writable(dataset, version)
        _validate(meta, dataset, version)
        _estimator_matches(estimator, meta["feature_names"])
        directory = self._directory(dataset)
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / version
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Model version already exists: {version}")
        with tempfile.TemporaryDirectory(dir=directory, prefix=".build-") as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            joblib.dump(estimator, stage / "estimator.joblib", compress=3)
            meta["artifact_sha256"] = _digest(stage / "estimator.joblib")
            (stage / "metadata.json").write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            (stage / "metadata.sha256").write_text(
                _digest(stage / "metadata.json") + "\n",
                encoding="utf-8",
            )
            # A concurrently published complete (nonempty) directory cannot be replaced by rename.
            stage.rename(dest)
        if default:
            self.set_default(dataset, version)
        return copy.deepcopy(meta)

    def set_default(self, dataset, version):
        self.require_writable(dataset, version)
        metadata, _ = self.load(dataset, version)
        cold = metadata["feature_profile"] == SPARKOV_COLD_PROFILE
        directory = self._directory(dataset)
        with tempfile.NamedTemporaryFile(
            "w",
            dir=directory,
            prefix=".default-",
            delete=False,
            encoding="utf-8",
        ) as f:
            f.write(version + "\n")
        try:
            os.replace(
                f.name, directory / ("default-cold.txt" if cold else "default.txt")
            )
        finally:
            Path(f.name).unlink(missing_ok=True)

    def _metadata(self, dataset, version):
        _token(dataset)
        _token(version)
        pinned = _frozen_models().get((dataset, version)) if self.frozen else None
        if self.frozen and pinned is None:
            raise ModelUnavailable(version)
        directory = self._directory(dataset) / _token(version)
        if directory.is_symlink():
            raise BundleError("Invalid bundle directory")
        if not directory.is_dir():
            raise ModelUnavailable(version)
        meta_file = _regular(directory / "metadata.json")
        contents = meta_file.read_bytes()
        checksum = (
            _regular(directory / "metadata.sha256").read_text(encoding="utf-8").strip()
        )
        digest = hashlib.sha256(contents).hexdigest()
        if pinned is not None and not hmac.compare_digest(
            digest, pinned["metadata_sha256"]
        ):
            raise BundleError(
                "Frozen release metadata does not match its trusted digest"
            )
        if not hmac.compare_digest(digest, checksum):
            raise BundleError("Metadata checksum mismatch")
        try:
            meta = json.loads(contents)
        except (UnicodeError, ValueError) as exc:
            raise BundleError("Invalid metadata encoding") from exc
        _validate(meta, dataset, version)
        if not re.fullmatch("[a-f0-9]{64}", str(meta.get("artifact_sha256"))):
            raise BundleError("Invalid artifact checksum")
        if pinned is not None and (
            meta["feature_profile"] != pinned["feature_profile"]
            or meta["model_name"] != pinned["model_name"]
            or meta["artifact_sha256"] != pinned["artifact_sha256"]
            or float(meta["threshold"]).hex() != pinned["threshold_hex"]
        ):
            raise BundleError("Bundle is incompatible with the frozen release manifest")
        return directory, meta

    def list_models(self, *, verify_artifacts=False):
        """List metadata. Optional artifact verification never deserializes a model."""
        if self.frozen:
            return [
                self._listing(dataset, version, False, verify_artifacts)
                for dataset, version in sorted(_frozen_models())
            ]
        entries = []
        for dataset in sorted(RAW_FIELDS):
            directory = self._directory(dataset)
            if not directory.exists():
                continue
            defaults = {self._default(dataset)}
            if dataset == "sparkov":
                defaults.add(self._default(dataset, cold=True))
            for child in sorted(directory.iterdir()):
                if child.name.startswith(".") or not child.is_dir():
                    continue
                try:
                    entry = self._listing(
                        dataset, child.name, child.name in defaults, verify_artifacts
                    )
                except (BundleError, ModelUnavailable, OSError):
                    if not verify_artifacts:
                        raise
                    continue
                entries.append(entry)
        return entries

    def _listing(self, dataset, version, default, verify_artifacts):
        directory, meta = self._metadata(dataset, version)
        if verify_artifacts:
            artifact = _regular(directory / "estimator.joblib")
            if not hmac.compare_digest(_digest(artifact), meta["artifact_sha256"]):
                raise BundleError("Estimator checksum mismatch")
        if self.frozen:
            meta["score_kind"] = "platt_probability"
        return {**meta, "is_default": default}

    def load(self, dataset, version=None, *, cold=False):
        if version is None:
            if self.frozen:
                raise ModelUnavailable("An explicit frozen model version is required")
            version = self._default(dataset, cold=cold)
            if version is None:
                raise ModelUnavailable(f"No default for {dataset}")
        with self._lock:
            directory, meta = self._metadata(dataset, version)
            path = directory / "estimator.joblib"
            key = dataset, version
            identity = (_identity(path), meta["artifact_sha256"])
            cached = self._cache.get(key)
            if cached is None or cached[0] != identity:
                with path.open("rb") as f:
                    checksum = hashlib.file_digest(f, "sha256").hexdigest()
                    if not hmac.compare_digest(checksum, meta["artifact_sha256"]):
                        raise BundleError("Estimator checksum mismatch")
                    f.seek(0)
                    estimator = joblib.load(f)
                _estimator_matches(estimator, meta["feature_names"])
                self._cache[key] = identity, estimator
            estimator = self._cache[key][1]
            _estimator_matches(estimator, meta["feature_names"])
            return copy.deepcopy(meta), estimator
