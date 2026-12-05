"""Repack the admitted wheel with the compiled native-only v4 candidate change."""

import base64
import csv
from hashlib import file_digest, sha256
from io import StringIO
import json
from pathlib import Path
import zipfile


ROOT = Path.cwd()
OLD = ROOT.parent / "37.2-official-258741-SgCc8Jbh"
ABI = "taverngym/_core.abi3.so"
ORIGINAL_WHEEL = "01b9963c8cf7b9beaff9419b3369fdb23f685ee780aba46b19e297d0e57f8766"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    old = next((OLD / "wheels").glob("taverngym-*.whl"))
    assert digest(old) == ORIGINAL_WHEEL
    compiled = ROOT / "cargo/release/lib_core.so"
    new = ROOT / "wheels" / old.name
    new.parent.mkdir(exist_ok=True)
    zip_draft = new.with_suffix(".tmp")
    record = StringIO()
    csv_out = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(old) as template, zipfile.ZipFile(zip_draft, "w", zipfile.ZIP_DEFLATED) as output:
        rec_name = next(name for name in template.namelist() if name.endswith(".dist-info/RECORD"))
        for name in template.namelist():
            if name.endswith("/") or name == rec_name:
                continue
            data = compiled.read_bytes() if name == ABI else template.read(name)
            output.writestr(name, data)
            content_hash = base64.urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            csv_out.writerow((name, "sha256=" + content_hash, str(len(data))))
        csv_out.writerow((rec_name, "", ""))
        output.writestr(rec_name, record.getvalue())
    zip_draft.replace(new)
    with zipfile.ZipFile(new) as archive:
        assert archive.testzip() is None
        archive.extractall(ROOT / "package")
    release = {"wheel": str(new), "sha256": digest(new), "native_sha256": digest(compiled)}
    (ROOT / "wheel.json").write_text(json.dumps(release, indent=2) + "\n")
    print(release, flush=True)


if __name__ == "__main__":
    main()
