"""Install a confirmed NUS export and validate model inference before switching Desktop."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "desktop"))
from live_session import CLIENT_BUILD, GAME_DIR, LiveLog
from release_deployment import OFFICIAL, OfficialDeployment, ReleasePolicy, digest, read


def write(path, value):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(json.dumps(value, indent=2) + "\n")
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def install(export, wheel, catalog, native_commit):
    export = export.resolve()
    release = read(export / "qualification.json")
    decision = read(export / "deployment.json")
    if (digest(export / "qualification.json") != decision["qualification_sha256"]
            or digest(export / "confirmation-summary.json") != decision["confirmation_sha256"]
            or digest(catalog) != decision["catalog_sha256"] or decision["client_build"] != CLIENT_BUILD):
        raise ValueError("Source release or catalog digest mismatch")
    wheel_sha = digest(wheel)
    deployment_sha = digest(export / "deployment.json")
    name = f"bundle-{release['engine']}-{deployment_sha[:12]}-{wheel_sha[:12]}"
    OFFICIAL.mkdir(parents=True, exist_ok=True)
    dest = OFFICIAL / name
    if not dest.exists():
        with TemporaryDirectory(dir=OFFICIAL, prefix=".install-") as tmp:
            stage = Path(tmp) / name
            stage.mkdir()
            for filename in ("qualification.json", "deployment.json", "confirmation-summary.json"):
                shutil.copyfile(export / filename, stage / filename)
            for label, spec in release["roster"].items():
                if Path(label).name != label or digest(export / (label + ".pt")) != spec["sha256"]:
                    raise ValueError("Invalid model in release roster")
                shutil.copyfile(export / (label + ".pt"), stage / (label + ".pt"))
            (stage / "catalog").mkdir()
            shutil.copyfile(catalog, stage / "catalog/replay-catalog.json")
            package = stage / "python"
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(package)
            python_hashes = {p.relative_to(package).as_posix():digest(p) for p in (package / "taverngym").glob("*.py")}
            write(stage / "windows.json", dict(client_build=CLIENT_BUILD, engine=release["engine"],
                  qualification_sha256=decision["qualification_sha256"], catalog_sha256=decision["catalog_sha256"],
                  windows_wheel_sha256=wheel_sha, windows_native_commit=native_commit, package="python",
                  binary_sha256=digest(package / "taverngym/_core.pyd"), python_sha256=python_hashes))
            try:
                stage.rename(dest)
            except FileExistsError:
                if not dest.is_dir():
                    raise
    deployment = OfficialDeployment.open(dest, include_local_models=False)
    if (deployment.windows["windows_wheel_sha256"] != wheel_sha or digest(dest / "deployment.json") != deployment_sha
            or set(deployment.models()) != set(release["roster"])
            or deployment.default_model() != decision["model"]):
        raise ValueError("Installed bundle differs from requested release")
    log = LiveLog(GAME_DIR, deployment=deployment)
    for label in deployment.models():
        policy = ReleasePolicy(label, deployment)
        game = policy.engine.Game(372258741, policy.engine.hsrl_config_json())
        action = policy.action(game)
        game.step(0, action)
        if len(log.definitions) + 1 != policy.engine.N_CARDS:
            raise ValueError("Compiled vocabulary and installed catalog differ")
    write(OFFICIAL / "active.json", dict(directory=name, windows_sha256=digest(dest / "windows.json")))
    if OfficialDeployment.open(include_local_models=False).default_model() != decision["model"]:
        raise RuntimeError("Release pointer verification failed")
    print(json.dumps({"active":decision["model"], "bundle":str(dest), "engine":release["engine"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("native_commit")
    args = parser.parse_args()
    install(args.export, args.wheel, args.catalog, args.native_commit)
