# Model Registry và khôi phục

Registry R1 và historical validation envelopes đã được phép phân phối. Khi release công khai, tải asset có checksum theo [Full Research Release](FULL_RESEARCH_RELEASE.md). Phần khôi phục bên dưới dùng cho archive nghiên cứu đầy đủ do custodian quản lý và kiểm exact replay.

## Restore trước khi deserialize

1. Lấy archive và digest qua kênh Owner/custodian cấp quyền. SHA-256 chính thức là `0928b85cd67ec07bd8658d8fadfd735b86ded8e1fc1ace0fb37b0fca9092392c`. Gói chứa Python/joblib artifacts có thể thực thi code khi được load. Chỉ dùng archive đã được xác thực.
2. Dùng thư mục mới có quyền truy cập giới hạn. So SHA archive rồi giải nén và xác minh package.

```sh
umask 077
shasum -a 256 "$ARCHIVE"
mkdir "$RESTORED"
tar -xzf "$ARCHIVE" -C "$RESTORED"
python3.11 "$RESTORED/payload/tools/verify_payload.py" "$RESTORED"
```

3. Nạp bốn release identifiers từ source pin [frozen-release.json](../config/frozen-release.json). `AI4LIFE_FROZEN_RELEASE=1` yêu cầu explicit root và explicit version. Có thể dùng `--frozen --registry PATH` ở CLI. Đặt filesystem/mount chỉ đọc khi khả dụng. RC kiểm metadata digest từ code pin, checksum local, estimator bytes trên descriptor được load, contract fields và threshold bits. Kiểm model theo `python -m verification.verify_frozen --restored "$RESTORED"`.
4. Private Linux/macos runtime có thể dùng ABI khác dù cùng package version; kiểm score fingerprint và parity để chứng minh phạm vi. Đối chiếu [Giới hạn](KNOWN_LIMITATIONS.md) và biên bản verification do custodian cấp khi phục hồi archive.

## Hai loại registry dùng tới

| Chế độ | Discovery | Ghi |
|---|---|---|
| Frozen | Explicit `AI4LIFE_REGISTRY` và `AI4LIFE_FROZEN_RELEASE=1`/CLI `--frozen`. Chỉ list bốn identities, source giữ names cũ. | API/CLI inference chỉ đọc; training và publication từ chối frozen path/versions. |
| Local training | Explicit directory hoặc default theo source trang bị local. Registry v0.1.1 historical import tương thích. | Publish staging/rename với version duy nhất, đặt default sau so sánh. Dùng root khác với release. |

Cấu trúc `<dataset>/<model_version>/metadata.json`, `metadata.sha256`, `estimator.joblib`. Schema và feature order giữ đúng metadata. Bundle Platt tham chiếu `src.models.calibration.CalibratedEstimator` và fitted adapters, trong đó `src.models.research.clip_scaled` là import path ABI. Switch version bằng selection sau verification; rollback cần version/môi trường cũ đã kiểm, giữ immutable bytes. Giữ archive khôi phục đầy đủ trong storage do custodian quản lý. Registry công khai sử dụng asset đã xác minh từ release. Owner Acceptance Receipt nằm cạnh archive trong kho workspace.
