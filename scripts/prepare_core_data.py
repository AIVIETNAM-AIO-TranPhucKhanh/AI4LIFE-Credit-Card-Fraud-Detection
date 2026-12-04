"""Prepare the pinned public research CSV for each supported P0 dataset."""

import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlopen

from src.preprocessing.dataset_files import extract_files, stage_files
from src.preprocessing.source_identity import DEVELOPMENT_SHA256
from src.preprocessing.sparkov import SPARKOV_DATASET, TRAIN_FILE
from src.preprocessing.ulb import ULB_DATASET, ULB_FILE

# Source versions and official CSV byte checksums. ULB is a single source file.
# Sparkov is CC0 and ULB is released by Worldline/ULB under ODbL/DbCL.
PUBLIC_SOURCES = {
    "sparkov": (
        SPARKOV_DATASET,
        1,
        TRAIN_FILE,
        next(iter(DEVELOPMENT_SHA256["sparkov"])),
    ),
    "ulb": (
        ULB_DATASET,
        3,
        ULB_FILE,
        next(iter(DEVELOPMENT_SHA256["ulb"])),
    ),
}


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Content checksum mismatch for {path.name}")


def prepare(dataset, root, local_file=None):
    slug, version, filename, digest = PUBLIC_SOURCES[dataset]
    directory = root / "raw" / dataset
    destination = directory / filename
    if not destination.is_file():
        if directory.exists():
            raise ValueError(
                f"Existing incomplete directory {directory}; choose a new data root"
            )
        with stage_files(directory, (filename,)) as staged:
            csv_path = staged / filename
            if local_file is not None:
                verify(local_file, digest)
                shutil.copyfile(local_file, csv_path)
            else:
                url = f"https://api.kaggle.com/v1/datasets/download/{slug}/{filename}?datasetVersionNumber={version}"
                archive = staged.parent / "source.zip"
                with urlopen(url, timeout=180) as response, archive.open("xb") as out:
                    shutil.copyfileobj(response, out)
                extract_files(archive, staged, (filename,))
            csv_path.chmod(0o600)
            verify(csv_path, digest)
    verify(destination, digest)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PUBLIC_SOURCES, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--local-file",
        type=Path,
        help="Reuse an existing official CSV with the pinned checksum",
    )
    args = parser.parse_args()
    print(prepare(args.dataset, args.data_dir, args.local_file))


if __name__ == "__main__":
    main()
