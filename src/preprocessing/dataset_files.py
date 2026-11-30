import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


# Kiểm tra các tệp bắt buộc và chỉ lưu thư mục sau khi đã ghi đầy đủ.
def require_files(directory: Path, filenames: tuple[str, ...]) -> None:
    for filename in filenames:
        path = directory / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty {filename}")


@contextmanager
def stage_files(destination: Path, filenames: tuple[str, ...]):
    parent = destination.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    if destination.resolve().parent != parent:
        raise ValueError("Invalid output directory")

    with TemporaryDirectory(prefix=".dataset-", dir=parent) as temporary:
        staged = Path(temporary) / "files"
        staged.mkdir()
        yield staged
        require_files(staged, filenames)
        if not staged.resolve().is_relative_to(parent) or destination.resolve().parent != parent:
            raise ValueError("Invalid output directory")
        try:
            staged.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            require_files(destination, filenames)


# Chỉ đọc file ZIP cần dùng của từng dataset.
def extract_files(archive_path: Path, destination: Path, filenames: tuple[str, ...]) -> None:
    with ZipFile(archive_path) as archive:
        for filename in filenames:
            try:
                member = archive.getinfo(filename)
            except KeyError:
                raise ValueError(f"Missing from ZIP: {filename}") from None
            with archive.open(member) as source, (destination / filename).open("wb") as output:
                shutil.copyfileobj(source, output)


# Dùng Kaggle CLI khi chưa có dữ liệu gốc tại máy.
def download_files(dataset_handle: str, destination: Path, filenames: tuple[str, ...]) -> None:
    if destination.exists():
        require_files(destination, filenames)
        return

    with stage_files(destination, filenames) as staged:
        try:
            subprocess.run(
                ["kaggle", "datasets", "download", "-d", dataset_handle, "-p", str(staged.parent), "-q"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError:
            raise ValueError("Install Kaggle CLI: python -m pip install kaggle") from None
        except subprocess.CalledProcessError:
            raise ValueError(f"Kaggle download failed for {dataset_handle}. Check login and network.") from None

        archive_name = f"{dataset_handle.rsplit('/', 1)[-1]}.zip"
        require_files(staged.parent, (archive_name,))
        extract_files(staged.parent / archive_name, staged, filenames)
