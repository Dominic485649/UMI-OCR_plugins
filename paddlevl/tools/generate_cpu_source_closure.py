"""Lock matching source forms required by the CPU bundle's MPL/LGPL payload."""

import argparse
import hashlib
import json
import re
import tarfile
import zipfile
from datetime import date
from pathlib import Path


SOURCES = (
    {
        "component": "certifi",
        "package": "certifi",
        "license": "MPL-2.0",
        "filename": "certifi-{version}.tar.gz",
        "upstream_source": "https://files.pythonhosted.org/packages/source/c/certifi/certifi-{version}.tar.gz",
        "member": "certifi-{version}/certifi/cacert.pem",
        "source_availability_obligation": "The matching source form is retained because certifi's distributed CA bundle is MPL-2.0 Covered Software.",
    },
    {
        "component": "python-bidi",
        "package": "python-bidi",
        "license": "LGPL-3.0-only",
        "filename": "python_bidi-{version}.tar.gz",
        "upstream_source": "https://files.pythonhosted.org/packages/source/p/python-bidi/python_bidi-{version}.tar.gz",
        "member": "python_bidi-{version}/COPYING.LESSER",
        "source_availability_obligation": "The matching source form is retained for the dynamically loaded python-bidi extension.",
    },
    {
        "component": "GEOS bundled by Shapely",
        "package": "GEOS",
        "license": "LGPL-2.1-or-later",
        "filename": "geos-{version}.tar.bz2",
        "upstream_source": "https://download.osgeo.org/geos/geos-{version}.tar.bz2",
        "member": "geos-{version}/COPYING",
        "source_availability_obligation": "The matching GEOS source form is retained for the dynamically loaded Shapely GEOS DLLs.",
    },
)

PYPDFIUM2_VERSION = "5.12.1"
PYPDFIUM2_WHEEL_SOURCE_COMMIT = "4a2636051ff4a841966be01484f4a70b4309b55c"
PYPDFIUM2_TAG_COMMIT = "b3e7e67a1e35c9436b52cb043d476b89ec8c38cb"
PDFIUM_VERSION = "152.0.7947.0"
PDFIUM_RELEASE_TAG = "chromium/7947"
PDFIUM_RELEASE_COMMIT = "a068e5317bb780d0afdf00d8b341938d9f36d2fe"
PYPDFIUM_LICENSE_IDS = ("BSD-3-Clause", "Apache-2.0", "CC-BY-4.0")


def stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_record(path, staging_root):
    return {
        "artifact_path": path.relative_to(staging_root).as_posix(),
        "SHA256": sha256(path),
        "size": path.stat().st_size,
    }


def package_versions(vendor):
    result = {}
    for metadata in vendor.glob("*.dist-info/METADATA"):
        text = metadata.read_text("utf-8", errors="replace")
        name = re.search(r"^Name: (.+)$", text, re.MULTILINE)
        version = re.search(r"^Version: (.+)$", text, re.MULTILINE)
        if name and version:
            result[re.sub(r"[-_.]+", "-", name.group(1)).lower()] = version.group(1)
    return result


def geos_version(vendor):
    for path in vendor.glob("shapely-*.dist-info/DELVEWHEEL"):
        match = re.search(r"geos-(\d+\.\d+\.\d+)\\\\bin", path.read_text("utf-8", errors="replace"))
        if match:
            return match.group(1)
    names = [path.name for path in (vendor / "shapely.libs").glob("geos-*.dll")]
    match = next((re.fullmatch(r"geos-(\d+)-(\d+)-(\d+)\.dll", name) for name in names), None)
    if not match:
        raise RuntimeError("Shapely GEOS DLL version cannot be determined from the copied vendor artifact")
    return ".".join(match.groups())


def archive_has_member(path, member):
    try:
        with tarfile.open(path, "r:*") as archive:
            extracted = archive.extractfile(member)
            return extracted is not None and bool(extracted.read(1))
    except (OSError, tarfile.TarError):
        return False


def source_asset(assets_root, staging_root, filename):
    original = assets_root / filename
    copied = staging_root / "source" / "third_party" / filename
    if not original.is_file() or not copied.is_file() or sha256(original) != sha256(copied):
        raise RuntimeError(f"Reviewed source asset is missing or changed while staging: {filename}")
    return copied


def json_payload(path, label):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid {label} evidence snapshot: {path}") from exc


def pypi_file(payload, filename):
    records = [entry for entry in payload.get("urls", []) if entry.get("filename") == filename]
    if len(records) != 1:
        raise RuntimeError(f"PyPI evidence does not identify exactly one {filename} record")
    return records[0]


def github_release_asset(payload, filename):
    records = [entry for entry in payload.get("assets", []) if entry.get("name") == filename]
    if len(records) != 1:
        raise RuntimeError(f"GitHub release evidence does not identify exactly one {filename} asset")
    return records[0]


def verified_pypdfium_bundle(staging_root, vendor, assets_root, versions):
    version = versions.get("pypdfium2")
    if version != PYPDFIUM2_VERSION:
        raise RuntimeError(f"pypdfium2 version must be explicitly reviewed, got {version!r}")

    names = {
        "wheel": f"pypdfium2-{version}-py3-none-win_amd64.whl",
        "sdist": f"pypdfium2-{version}.tar.gz",
        "pypi": f"pypdfium2-pypi-{version}.json",
        "provenance": f"pypdfium2-pypi-wheel-provenance-{version}.json",
        "release": f"pypdfium2-release-{version}.github.json",
        "wheel_commit": f"pypdfium2-wheel-source-{PYPDFIUM2_WHEEL_SOURCE_COMMIT}.github.json",
        "tag": f"pypdfium2-tag-{version}.github.json",
        "pdfium_release": "pdfium-binaries-chromium-7947.github.json",
        "pdfium_commit": f"pdfium-binaries-commit-{PDFIUM_RELEASE_COMMIT}.github.json",
        "pdfium_binary": "pdfium-win-x64.tgz",
    }
    assets = {key: source_asset(assets_root, staging_root, filename) for key, filename in names.items()}
    pypi = json_payload(assets["pypi"], "PyPI")
    if pypi.get("info", {}).get("version") != version:
        raise RuntimeError("PyPI pypdfium2 snapshot version does not match the copied vendor")
    wheel_record = pypi_file(pypi, names["wheel"])
    sdist_record = pypi_file(pypi, names["sdist"])
    if wheel_record.get("digests", {}).get("sha256") != sha256(assets["wheel"]):
        raise RuntimeError("pypdfium2 wheel hash does not match the official PyPI snapshot")
    if sdist_record.get("digests", {}).get("sha256") != sha256(assets["sdist"]):
        raise RuntimeError("pypdfium2 source distribution hash does not match the official PyPI snapshot")

    wheel_commit = json_payload(assets["wheel_commit"], "pypdfium2 wheel source commit")
    tag = json_payload(assets["tag"], "pypdfium2 tag")
    release = json_payload(assets["release"], "pypdfium2 release")
    if (
        wheel_commit.get("sha") != PYPDFIUM2_WHEEL_SOURCE_COMMIT
        or tag.get("tag") != version
        or tag.get("object", {}).get("type") != "commit"
        or tag.get("object", {}).get("sha") != PYPDFIUM2_TAG_COMMIT
        or release.get("tag_name") != version
        or release.get("html_url") != f"https://github.com/pypdfium2-team/pypdfium2/releases/tag/{version}"
    ):
        raise RuntimeError("pypdfium2 GitHub revision evidence does not match the reviewed release")
    release_wheel = github_release_asset(release, names["wheel"])
    if release_wheel.get("digest") != f"sha256:{sha256(assets['wheel'])}":
        raise RuntimeError("pypdfium2 GitHub release asset digest does not match the copied wheel")

    pdfium_release = json_payload(assets["pdfium_release"], "PDFium release")
    pdfium_commit = json_payload(assets["pdfium_commit"], "PDFium release commit")
    pdfium_asset = github_release_asset(pdfium_release, names["pdfium_binary"])
    if (
        pdfium_release.get("tag_name") != PDFIUM_RELEASE_TAG
        or pdfium_commit.get("sha") != PDFIUM_RELEASE_COMMIT
        or pdfium_asset.get("digest") != f"sha256:{sha256(assets['pdfium_binary'])}"
    ):
        raise RuntimeError("PDFium binary release evidence does not match the reviewed release")

    installed_dll = vendor / "pypdfium2_raw" / "pdfium.dll"
    version_path = vendor / "pypdfium2_raw" / "version.json"
    if not installed_dll.is_file() or not version_path.is_file():
        raise RuntimeError("The copied pypdfium2 runtime lacks pdfium.dll or version.json")
    version_json = json_payload(version_path, "installed PDFium version")
    installed_version = ".".join(str(version_json.get(key)) for key in ("major", "minor", "build", "patch"))
    if (
        installed_version != PDFIUM_VERSION
        or version_json.get("origin") != "pdfium-binaries"
        or version_json.get("flags") != []
    ):
        raise RuntimeError("Installed PDFium version metadata does not match the reviewed no-feature release")

    with zipfile.ZipFile(assets["wheel"]) as wheel:
        required_members = {
            "pypdfium2_raw/pdfium.dll",
            "pypdfium2_raw/version.json",
            f"pypdfium2-{version}.dist-info/licenses/LICENSES/Apache-2.0.txt",
            f"pypdfium2-{version}.dist-info/licenses/LICENSES/BSD-3-Clause.txt",
            f"pypdfium2-{version}.dist-info/licenses/LICENSES/CC-BY-4.0.txt",
        }
        members = set(wheel.namelist())
        if not required_members <= members:
            raise RuntimeError("pypdfium2 wheel is missing required binary/version/license members")
        wheel_dll_hash = stream_sha256(wheel.open("pypdfium2_raw/pdfium.dll"))
        wheel_version = json.loads(wheel.read("pypdfium2_raw/version.json"))
        wheel_notices = sorted(
            name
            for name in members
            if name.startswith(f"pypdfium2-{version}.dist-info/licenses/") and not name.endswith("/")
        )
    with tarfile.open(assets["pdfium_binary"], "r:gz") as archive:
        release_dll = archive.extractfile("bin/pdfium.dll")
        if release_dll is None:
            raise RuntimeError("Official PDFium release asset has no bin/pdfium.dll")
        release_dll_hash = stream_sha256(release_dll)
        release_notices = sorted(
            Path(member.name).name
            for member in archive.getmembers()
            if member.isfile() and member.name.startswith("licenses/")
        )
    with tarfile.open(assets["sdist"], "r:gz") as archive:
        members = {member.name for member in archive.getmembers() if member.isfile()}
        if not {
            f"pypdfium2-{version}/README.md",
            f"pypdfium2-{version}/LICENSES/Apache-2.0.txt",
            f"pypdfium2-{version}/LICENSES/BSD-3-Clause.txt",
        } <= members:
            raise RuntimeError("pypdfium2 source distribution is incomplete")
    if wheel_version != version_json or sha256(installed_dll) != wheel_dll_hash or wheel_dll_hash != release_dll_hash:
        raise RuntimeError("The copied PDFium DLL does not byte-match both reviewed upstream artifacts")

    build_notice_names = {
        Path(name).name
        for name in wheel_notices
        if "/BUILD_LICENSES/" in name
    }
    if not set(release_notices) <= build_notice_names:
        raise RuntimeError("pypdfium2 wheel does not retain every PDFium release license notice")
    notice_paths = [vendor / name for name in wheel_notices]
    if not all(path.is_file() for path in notice_paths):
        raise RuntimeError("Copied pypdfium2 runtime no longer retains its wheel license inventory")

    return {
        "component": "pypdfium2/PDFium runtime bundle",
        "package": "pypdfium2",
        "package_version": version,
        "artifact": artifact_record(installed_dll, staging_root),
        "pdfium_version": installed_version,
        "upstream_source": "https://github.com/bblanchon/pdfium-binaries/releases/tag/chromium/7947",
        "upstream_revision": f"{PDFIUM_RELEASE_TAG} @ {PDFIUM_RELEASE_COMMIT}",
        "pypdfium2_upstream_source": "https://github.com/pypdfium2-team/pypdfium2",
        "pypdfium2_upstream_revision": PYPDFIUM2_WHEEL_SOURCE_COMMIT,
        "pypdfium2_release_tag_commit": PYPDFIUM2_TAG_COMMIT,
        "license": "Composite pypdfium2/PDFium wheel license bundle; retain the complete embedded notice inventory.",
        "license_spdx": None,
        "spdx_license_identifiers": list(PYPDFIUM_LICENSE_IDS),
        "redistribution_basis": "The copied DLL byte-matches the published pypdfium2 Windows wheel and the official pdfium-binaries chromium/7947 release asset.",
        "required_notices": [artifact_record(path, staging_root) for path in notice_paths],
        "source_availability_obligation": "Retain every bundled license notice and the exact upstream source/revision records. The matching pypdfium2 source distribution is included for review; this composite record does not infer a license obligation beyond the retained notices.",
        "modification_status": "unmodified published wheel artifact",
        "evidence_snapshots": [artifact_record(path, staging_root) for path in assets.values()],
        "wheel_binary_SHA256": wheel_dll_hash,
        "pdfium_release_binary_SHA256": release_dll_hash,
        "pdfium_release_notice_files": release_notices,
    }


def generate(staging_root, vendor, assets_root, output):
    staging_root, vendor, assets_root, output = map(lambda path: Path(path).resolve(), (staging_root, vendor, assets_root, output))
    versions = package_versions(vendor)
    component_versions = {
        "certifi": versions.get("certifi"),
        "python-bidi": versions.get("python-bidi"),
        "GEOS": geos_version(vendor),
    }
    if not component_versions["certifi"] or not component_versions["python-bidi"] or not versions.get("pypdfium2"):
        raise RuntimeError("The CPU vendor is missing certifi, python-bidi, or pypdfium2 metadata")
    records = []
    for source in SOURCES:
        version = component_versions[source["package"]]
        filename = source["filename"].format(version=version)
        asset = assets_root / filename
        member = source["member"].format(version=version)
        if not asset.is_file() or not archive_has_member(asset, member):
            raise RuntimeError(f"Matching source archive is absent or invalid: {asset}")
        records.append(
            {
                "component": source["component"],
                "package": source["package"],
                "version": version,
                "license": source["license"],
                "artifact_path": (Path("source") / "third_party" / filename).as_posix(),
                "SHA256": sha256(asset),
                "upstream_source": source["upstream_source"].format(version=version),
                "source_member": member,
                "source_availability_obligation": source["source_availability_obligation"],
                "modified": False,
            }
        )
    mpl = assets_root / "MPL-2.0.txt"
    if not mpl.is_file() or "Mozilla Public License Version 2.0" not in mpl.read_text("utf-8", errors="replace"):
        raise RuntimeError("A complete MPL-2.0 text is required in the reviewed source assets")
    pdfium_bundle = verified_pypdfium_bundle(staging_root, vendor, assets_root, versions)
    payload = {
        "schema_version": 1,
        "verification_date": date.today().isoformat(),
        "source_archives": records,
        "pypdfium2_pdfium_bundle": pdfium_bundle,
        "license_texts": [
            {
                "license": "MPL-2.0",
                "artifact_path": "LICENSES/MPL-2.0.txt",
                "SHA256": sha256(mpl),
                "upstream_source": "https://www.mozilla.org/en-US/MPL/2.0/",
            }
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.staging_root, args.vendor, args.assets_root, args.output)


if __name__ == "__main__":
    main()
