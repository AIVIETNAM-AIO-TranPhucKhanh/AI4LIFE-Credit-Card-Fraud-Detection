# Các hàm dùng chung để tải, giải nén, kiểm tra và lưu tệp dữ liệu.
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

# Đọc file ZIP dữ liệu của từng dataset.
def extract_files(archive_path: Path, destination: Path, filenames: tuple[str, ...]) -> None:
    with ZipFile(archive_path) as archive:
        for filename in filenames:
            try:
                member = archive.getinfo(filename)
            except KeyError:
                raise ValueError(f"Missing from ZIP: {filename}") from None
            with archive.open(member) as source, (destination / filename).open("wb") as output:
                shutil.copyfileobj(source, output)

# Chạy Kaggle CLI và giữ lại lý do lỗi thật (đăng nhập, rules, mạng) trong thông báo.
def _run_kaggle(args: list[str], failure: str) -> None:
    try:
        subprocess.run(
            args,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        raise ValueError(
            "Install Kaggle CLI: python -m pip install -r requirements/data.txt"
        ) from None
    except subprocess.CalledProcessError as error:
        detail = " ".join((error.output or "").split())[:300]
        raise ValueError(f"{failure}: {detail}" if detail else failure) from None

# Dùng Kaggle CLI để tải dữ liệu.
def download_files(dataset_handle: str, destination: Path, filenames: tuple[str, ...]) -> None:
    if destination.exists():
        require_files(destination, filenames)
        return

    with stage_files(destination, filenames) as staged:
        _run_kaggle(
            ["kaggle", "datasets", "download", "-d", dataset_handle, "-p", str(staged.parent), "-q"],
            f"Kaggle download failed for {dataset_handle}",
        )

        archive_name = f"{dataset_handle.rsplit('/', 1)[-1]}.zip"
        require_files(staged.parent, (archive_name,))
        extract_files(staged.parent / archive_name, staged, filenames)

def _extract_competition(
    competition: str, staged: Path, filenames: tuple[str, ...], archive: Path | None,
) -> None:
    if archive is not None and archive.is_file():
        extract_files(archive, staged, filenames)
        return

    download_dir = staged.parent
    _run_kaggle(
        ["kaggle", "competitions", "download", competition, "-p", str(download_dir), "-q"],
        f"Kaggle download failed for {competition}",
    )

    archive_name = f"{competition}.zip"
    require_files(download_dir, (archive_name,))
    downloaded = download_dir / archive_name
    extract_files(downloaded, staged, filenames)
    require_files(staged, filenames)
    if archive is not None:
        downloaded.replace(archive)

# Dùng ZIP có sẵn hoặc Kaggle CLI, bổ sung những tệp còn thiếu.
def download_competition_files(
    competition: str, destination: Path, filenames: tuple[str, ...], *, archive: Path | None = None,
) -> None:
    if not destination.exists():
        with stage_files(destination, filenames) as staged:
            _extract_competition(competition, staged, filenames, archive)
        return

    if not destination.is_dir() or destination.resolve().parent != destination.parent.resolve():
        raise ValueError("Invalid output directory")
    missing = tuple(
        name for name in filenames
        if not (destination / name).is_file() or (destination / name).stat().st_size == 0
    )
    if not missing:
        return

    with TemporaryDirectory(prefix=".dataset-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "files"
        staged.mkdir()
        _extract_competition(competition, staged, missing, archive)
        require_files(staged, missing)
        for name in missing:
            path = destination / name
            if not path.is_file() or path.stat().st_size == 0:
                (staged / name).replace(path)
    require_files(destination, filenames)
