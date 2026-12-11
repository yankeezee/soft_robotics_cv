"""Build and check ActuatorLab's debug APK with an existing local Android toolchain."""
from argparse import ArgumentParser
from configparser import ConfigParser
from csv import DictReader
from hashlib import file_digest
from io import StringIO
import os
from pathlib import Path, PurePosixPath
import re
from shutil import which
from subprocess import DEVNULL, SubprocessError, run
import sys
from tarfile import TarError, open as open_tar
from time import monotonic, sleep
from zipfile import BadZipFile, ZipFile


ABI = "x86_64"
PACKAGE = "org.actuatorlab.actuatorlab"
ACTIVITY = f"{PACKAGE}/org.kivy.android.PythonActivity"
ASSETS = {
    "synthetic_target/bench_demo.csv",
    "synthetic_target/calibration.json",
    "synthetic_target/left.png",
    "synthetic_target/right.png",
}
SOURCES = {
    "buildozer.spec", "main.py", "demo.py", "geometry.py", "recording.py", "recording_ui.py",
    "stereo_measurement.py", "stereo_ui.py",
} | ASSETS


def check_source(source):
    files = set()
    for root, directories, names in os.walk(source):
        folder = Path(root)
        if any((folder / name).is_symlink() for name in (*directories, *names)):
            raise ValueError(f"Symlink in the build inputs: {folder}")
        if folder == source:
            directories[:] = [d for d in directories if d not in {".buildozer", "bin"}]
        files.update((folder / name).relative_to(source).as_posix() for name in names)
    if files != SOURCES:
        raise ValueError(f"Expected the isolated source checkout. Missing: {sorted(SOURCES - files)}. "
                         f"Unexpected: {sorted(files - SOURCES)}.")

    config = ConfigParser(interpolation=None)
    config.read(source / "buildozer.spec", encoding="utf-8")
    app = config["app"]
    app_id = f"{app['package.domain']}.{app['package.name']}"
    if app_id != PACKAGE or app["android.archs"] != ABI or app["source.dir"] != ".":
        raise ValueError(f"Expected package {PACKAGE}, ABI {ABI}, and source.dir = .")
    extensions = {item.strip().lower() for item in app["source.include_exts"].split(",")}
    if not {"py", "csv", "json", "png"} <= extensions or "mp4" in extensions:
        raise ValueError("Unexpected asset filter in buildozer.spec")
    if app.getboolean("android.accept_sdk_license", fallback=False):
        raise ValueError("Disable automatic Android SDK license acceptance")
    print(f"SOURCE OK | {len(files)} files | {ABI} | synthetic assets present | MP4 absent", flush=True)
    return app


def build(args):
    app = check_source(args.source)
    if sys.platform != "linux" or args.source.is_relative_to(Path("/mnt")):
        raise ValueError("Build inside the WSL Linux filesystem using the isolated checkout")
    if args.api < app.getint("android.minapi"):
        raise ValueError("--api must be at least android.minapi")

    path = f"{args.buildozer.parent}{os.pathsep}{os.environ.get('PATH', '')}"
    if args.local_bin:
        if not args.local_bin.is_dir():
            raise ValueError(f"Local tool directory not found: {args.local_bin}")
        path = f"{args.local_bin}{os.pathsep}{path}"
    build_python = args.buildozer.with_name("python")
    missing = []
    license_file = args.sdk / "licenses/android-sdk-license"
    if not license_file.is_file() or not license_file.read_text(encoding="ascii").strip():
        missing.append(f"locally recorded Android SDK license at {license_file}")
    for file in (
        args.sdk / f"platforms/android-{args.api}/android.jar",
        args.sdk / "platform-tools/adb",
        args.ndk / "toolchains/llvm/prebuilt/linux-x86_64/bin/clang",
        args.buildozer, build_python,
    ):
        if not file.is_file():
            missing.append(str(file))
    legacy_tools = args.sdk / "tools"
    modern_tools = args.sdk / "cmdline-tools/latest"
    if not (legacy_tools / "bin/sdkmanager").is_file() and not (modern_tools / "bin/sdkmanager").is_file():
        missing.append(f"Linux command-line tools in {args.sdk}")
    if not any((p.parent / "aidl").is_file() for p in args.sdk.glob("build-tools/*/aapt2")):
        missing.append(f"Android Build-Tools in {args.sdk}")
    missing.extend(name for name in ("git", "java", "javac", "keytool", "cython", "zip", "unzip")
                   if not which(name, path=path))
    if missing:
        raise ValueError("BUILD BLOCKED. Missing input(s):\n  " + "\n  ".join(missing))

    # Buildozer looks in SDK/tools even with the current command-line-tools package.
    if not (legacy_tools / "bin/sdkmanager").is_file():
        if legacy_tools.exists() or legacy_tools.is_symlink():
            raise ValueError(f"Existing SDK tools path has no sdkmanager: {legacy_tools}")
        legacy_tools.symlink_to(modern_tools, target_is_directory=True)

    env = {key: value for key, value in os.environ.items() if not key.startswith(("APP_", "BUILDOZER_"))}
    env.update(PATH=path, ANDROID_HOME=str(args.sdk), ANDROID_SDK_ROOT=str(args.sdk))
    venv = build_python.parent.parent
    if (venv / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(venv)

    # Set configuration before Buildozer selects its Android target.
    launch = """
import sys
from buildozer import Buildozer

builder = Buildozer()
sdk, ndk, api = sys.argv[1:]
for key, value in {
    "android.sdk_path": sdk, "android.ndk_path": ndk, "android.api": api,
    "android.skip_update": "True", "android.accept_sdk_license": "False",
}.items():
    builder.config.set("app", key, value)
builder.run_command(["android", "debug"])
"""
    run([str(build_python), "-c", launch, str(args.sdk), str(args.ndk), str(args.api)],
        cwd=args.source, env=env, stdin=DEVNULL, check=True)
    apks = sorted(
        artifact for artifact in (args.source / "bin").glob(f"actuatorlab-{app['version']}*-debug.apk")
        if artifact.is_file()
    )
    if len(apks) != 1:
        raise ValueError(f"Expected one debug APK for version {app['version']} in {args.source / 'bin'}")
    print(f"BUILD OK | {apks[0]}", flush=True)
    inspect_apk(apks[0])


def inspect_apk(apk):
    with ZipFile(apk) as archive:
        names = archive.namelist()
        abis = {name.split("/")[1] for name in names if name.startswith("lib/") and name.endswith(".so")}
        if abis != {ABI} or "AndroidManifest.xml" not in names or "classes.dex" not in names:
            raise ValueError(f"Expected an Android APK with only {ABI} libraries, found {sorted(abis)}")
        if any(PurePosixPath(name).suffix.lower() == ".mp4" for name in names):
            raise ValueError("An MP4 is present at the APK level")
        with archive.open("assets/private.tar") as stream, open_tar(fileobj=stream, mode="r|*") as payload:
            assets = set()
            for entry in payload:
                if not entry.isfile():
                    continue
                name = PurePosixPath(entry.name)
                if name.suffix.lower() == ".mp4":
                    raise ValueError(f"MP4 in application payload: {name}")
                content = payload.extractfile(entry)
                with content:
                    header = content.read(8)
                    if header[4:8] == b"ftyp":
                        raise ValueError(f"Video container in application payload: {name}")
                    if name.as_posix() not in ASSETS:
                        continue
                    assets.add(name.as_posix())
                    if name.name == "bench_demo.csv":
                        text = (header + content.read()).decode("utf-8-sig")
                        rows = list(DictReader(StringIO(text)))
                        if not rows or any(row.get("source") != "synthetic" for row in rows):
                            raise ValueError("Bundled bench log is missing its synthetic label")
            if assets != ASSETS:
                raise ValueError(f"Missing synthetic APK assets: {sorted(ASSETS - assets)}")
    with apk.open("rb") as file:
        checksum = file_digest(file, "sha256").hexdigest()
    print(f"APK CONTENTS OK | {ABI} | 4 synthetic assets | no MP4 in app payload | SHA256 {checksum}",
          flush=True)


def verify(args):
    inspect_apk(args.apk)
    if not args.adb.is_file():
        raise ValueError(f"Local SDK adb not found: {args.adb}")
    adb_base = [str(args.adb), "-H", "127.0.0.1", "-P", "5037"]
    env = {key: value for key, value in os.environ.items() if key != "ADB_SERVER_SOCKET"}

    def adb(*command):
        result = run([*adb_base, *command], env=env, capture_output=True, text=True, timeout=90)
        if result.returncode:
            raise ValueError(f"adb {' '.join(command)} failed: {(result.stderr or result.stdout).strip()}")
        return result.stdout.strip()

    devices = adb("devices").splitlines()
    ready = [match[1] for line in devices if (match := re.fullmatch(r"(emulator-\d+)\s+device\s*", line))]
    if args.serial:
        ready = [serial for serial in ready if serial == args.serial]
    if len(ready) != 1:
        raise ValueError(f"Expected one online local Android emulator, found {ready}. "
                         "With multiple emulators, give --serial emulator-PORT.")

    serial = ready[0]

    def on_emulator(*command):
        return adb("-s", serial, *command)

    if on_emulator("shell", "getprop", "sys.boot_completed") != "1":
        raise ValueError(f"{serial} has not finished booting")
    primary = on_emulator("shell", "getprop", "ro.product.cpu.abi")
    if primary != ABI:
        raise ValueError(f"{serial} has ABI {primary}, expected {ABI}")
    install = on_emulator("install", "-r", str(args.apk))
    if "Success" not in install.splitlines():
        raise ValueError(f"Install was not confirmed: {install}")
    print(f"INSTALL OK | {serial}", flush=True)
    start = on_emulator("shell", "am", "start", "-W", "-n", ACTIVITY)
    if not re.search(r"(?mi)^Status:\s*ok\s*$", start):
        raise ValueError(f"Activity manager did not confirm launch: {start}")

    deadline = monotonic() + 25
    while monotonic() < deadline:
        focus = on_emulator("shell", "dumpsys", "activity", "activities")
        if any(PACKAGE + "/" in line and "resumedactivity" in line.lower() for line in focus.splitlines()):
            sleep(3)
            pid = on_emulator("shell", "pidof", PACKAGE)
            if re.fullmatch(r"\d+(?:\s+\d+)*", pid):
                print(f"LAUNCH OK | {serial} | {PACKAGE} | PID {pid}", flush=True)
                return
        sleep(1)
    raise ValueError("App activity did not stay in the foreground")


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("check", "build"):
        mode = modes.add_parser(name)
        mode.add_argument("--source", required=True, type=lambda path: Path(path).resolve())
        if name == "build":
            mode.add_argument("--sdk", required=True, type=lambda path: Path(path).resolve())
            mode.add_argument("--ndk", required=True, type=lambda path: Path(path).resolve())
            mode.add_argument("--api", required=True, type=int)
            mode.add_argument("--buildozer", type=lambda path: Path(path).resolve(),
                              default=Path(sys.executable).with_name("buildozer"))
            mode.add_argument("--local-bin", type=lambda path: Path(path).resolve())
    for name in ("inspect", "verify"):
        mode = modes.add_parser(name)
        mode.add_argument("--apk", required=True, type=lambda path: Path(path).resolve())
        if name == "verify":
            mode.add_argument("--adb", required=True, type=lambda path: Path(path).resolve())
            mode.add_argument("--serial")
    args = parser.parse_args()
    try:
        if args.mode == "check":
            check_source(args.source)
        elif args.mode == "build":
            build(args)
        elif args.mode == "inspect":
            inspect_apk(args.apk)
        else:
            verify(args)
    except (BadZipFile, KeyError, OSError, SubprocessError, TarError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
