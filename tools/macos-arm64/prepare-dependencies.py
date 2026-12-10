from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import os

snapshot = Path(__file__).resolve().parent
workspace = Path(sys.argv[1]).expanduser().resolve()
siv3d = Path(sys.argv[2]).expanduser().resolve()

manifest = json.loads(
	(snapshot / "dependency-manifest.json").read_text()
)

def sha256(path):
	digest = hashlib.sha256()

	with path.open("rb") as stream:
		for block in iter(lambda: stream.read(1024 * 1024), b""):
			digest.update(block)

	return digest.hexdigest()

def verify(path, expected):
	if sha256(path) != expected:
		raise RuntimeError(f"Checksum mismatch: {path}")

workspace.mkdir(mode=0o700, exist_ok=False)

downloads = workspace / "downloads"
sources = workspace / "sources"
builds = workspace / "builds"
prefix = workspace / "install"
libraries = workspace / "libraries/macOS"

for directory in (downloads, sources, builds, prefix, libraries):
	directory.mkdir(parents=True)

print("===== Verifying compatibility patches =====", flush=True)

for name, checksum in manifest["patches"].items():
	verify(snapshot / "patches" / name, checksum)
	print(f"{name}: OK", flush=True)

print("\n===== Obtaining dependency sources =====", flush=True)

cache = os.environ.get("EGAROUCID_ARM64_SOURCE_CACHE")

for dependency in manifest["dependencies"]:
	destination = downloads / dependency["archive"]

	if cache:
		shutil.copy2(
			Path(cache) / dependency["archive"],
			destination
		)
	else:
		subprocess.run(
			[
				"/usr/bin/curl",
				"--fail",
				"--location",
				"--retry", "3",
				"--proto", "=https",
				"--proto-redir", "=https",
				"--output", str(destination),
				dependency["url"]
			],
			check=True
		)

	verify(destination, dependency["sha256"])

	print(f"{destination.name}: OK", flush=True)


patches = {
	"zlib": "04-zlib-macos-compatibility.patch",
	"libpng": "05-libpng-macos-compatibility.patch",
	"harfbuzz": "06-harfbuzz-compiler-compatibility.patch",
	"boost": "07-boost-qvm-compiler-compatibility.patch",
	"opencv": "08-opencv-avfoundation-compatibility.patch"
}

print("\n===== Extracting clean dependency sources =====", flush=True)

for dependency in manifest["dependencies"]:
	name = dependency["name"]
	destination = sources / name
	destination.mkdir()

	subprocess.run(
		[
			"/usr/bin/tar",
			"-xf", str(downloads / dependency["archive"]),
			"--strip-components", "1",
			"-C", str(destination)
		],
		check=True
	)

	if name in patches:
		patch = snapshot / "patches" / patches[name]

		subprocess.run(
			["git", "apply", "--check", str(patch)],
			cwd=destination,
			check=True
		)

		subprocess.run(
			["git", "apply", str(patch)],
			cwd=destination,
			check=True
		)

		print(f"{name}: extracted and patched", flush=True)
	else:
		print(f"{name}: extracted", flush=True)

print("\n===== Staging original universal archives =====", flush=True)

for entry in manifest["originalUniversalArchives"]:
	source = siv3d / "Siv3D/lib/macOS" / entry["path"]
	destination = libraries / entry["path"]

	verify(source, entry["sha256"])

	destination.parent.mkdir(parents=True, exist_ok=True)
	shutil.copy2(source, destination)

	verify(destination, entry["sha256"])

	print(f"{entry['path']}: OK", flush=True)

print(f"\nReconstruction workspace: {workspace}")
print("Dependency preparation: PASSED")
