set -euo pipefail

export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export LC_ALL=C

snapshot="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

if [[ "$#" -ne 3 ]]; then
	echo "Usage: $0 <workspace> <Siv3D repository> <Egaroucid repository>" >&2
	exit 1
fi

workspace="$1"
siv3dRepository="$2"
egaroucidRepository="$3"

test "$(uname -m)" = arm64
test ! -e "$workspace"

case "$workspace" in
	/*) ;;
	*) echo "Workspace must be an absolute path" >&2; exit 1 ;;
esac

siv3dBase="$(cat "$snapshot/siv3d-base.txt")"
egaroucidBase="$(cat "$snapshot/egaroucid-base.txt")"

git -C "$siv3dRepository" cat-file -e "${siv3dBase}^{commit}"
git -C "$egaroucidRepository" cat-file -e "${egaroucidBase}^{commit}"

(
	cd "$snapshot"
	shasum -a 256 -c reconstruction-SHA256.txt
)

runLogged()
{
	local log="$1"

	shift

	if "$@" > "$log" 2>&1; then
		echo "PASSED: $log"
	else
		tail -n 100 "$log"
		echo "FAILED: $log" >&2
		exit 1
	fi
}

verifyApplication()
{
	local executable="$1"

	test -x "$executable"
	test "$(lipo -archs "$executable")" = arm64

	file "$executable"
	otool -L "$executable"

	otool -L "$executable" | awk '
		NR > 1 {
			if ($1 !~ /^\/System\/Library\// &&
				$1 !~ /^\/usr\/lib\//)
			{
				print "Unexpected dynamic dependency: " $1
				failed = 1
			}
		}
		END { exit failed }
	'
}

echo "===== Preparing dependency sources ====="

python3 "$snapshot/prepare-dependencies.py" \
	"$workspace" "$siv3dRepository"

mkdir -p "$workspace/logs" "$workspace/builds" "$workspace/install"

echo "===== Rebuilding dependencies ====="

runLogged "$workspace/logs/dependencies-all.log" \
	/bin/bash "$snapshot/build-dependencies.sh" \
	"$workspace" all

echo "===== Validating dependency architectures ====="

python3 - "$workspace" <<'PY'
from pathlib import Path
import subprocess
import sys

libraries = Path(sys.argv[1]) / "libraries/macOS"
archives = sorted(libraries.rglob("*.a"))

assert len(archives) == 24, len(archives)

for archive in archives:
	architectures = subprocess.check_output(
		["lipo", "-archs", str(archive)],
		text=True
	).split()

	assert "arm64" in architectures, archive

	print(
		f"{archive.relative_to(libraries)}: "
		f"{' '.join(architectures)}"
	)

print("Static archive architecture validation: PASSED")
PY

echo "===== Preparing Siv3D source ====="

git -C "$siv3dRepository" worktree add \
	--detach "$workspace/siv3d" "$siv3dBase"

(
	cd "$workspace/siv3d"

	for patch in "$snapshot"/patches/0[123]-*.patch; do
		git apply --check "$patch"
		git apply "$patch"
	done

	git diff --check

	git diff --binary HEAD > "$workspace/reconstructed-siv3d.patch"

	cmp "$workspace/reconstructed-siv3d.patch" \
		"$snapshot/siv3d.patch"

	boost="$workspace/siv3d/Dependencies/boost_1_83_0"

	mkdir -p "$boost"

	test ! -f "$boost/boost/version.hpp"

	tar -xf "$workspace/downloads/boost_1_83_0.tar.bz2" \
		--strip-components 1 \
		-C "$boost"

	(
		cd "$boost"

		git apply --check \
			"$snapshot/patches/07-boost-qvm-compiler-compatibility.patch"

		git apply \
			"$snapshot/patches/07-boost-qvm-compiler-compatibility.patch"
	)

	cmp "$boost/boost/qvm/quat_traits.hpp" \
		"$workspace/sources/boost/boost/qvm/quat_traits.hpp"

	mkdir -p macOS/OpenSiv3D-arm64.xcodeproj

	cp "$snapshot/projects/OpenSiv3D-arm64.pbxproj" \
		macOS/OpenSiv3D-arm64.xcodeproj/project.pbxproj

	plutil -lint macOS/OpenSiv3D-arm64.xcodeproj/project.pbxproj
)

commonFlags=(
	-configuration Release
	ARCHS=arm64
	ONLY_ACTIVE_ARCH=YES
	MACOSX_DEPLOYMENT_TARGET=12.0
	CODE_SIGNING_ALLOWED=NO
)

mkdir -p "$workspace/products/siv3d"
mkdir -p "$workspace/products/egaroucid"
mkdir -p "$workspace/libraries/macOS/siv3d"

siv3dFlags=(
	-project "$workspace/siv3d/macOS/OpenSiv3D-arm64.xcodeproj"
	"${commonFlags[@]}"
	"SYMROOT=$workspace/builds/siv3d/products"
	"OBJROOT=$workspace/builds/siv3d/objects"
	"CONFIGURATION_BUILD_DIR=$workspace/products/siv3d"
)

echo "===== Compiling Siv3D engine ====="

runLogged "$workspace/logs/siv3d-engine.log" \
	xcodebuild "${siv3dFlags[@]}" \
	-target Siv3D build

test "$(lipo -archs "$workspace/products/siv3d/libSiv3D.a")" = arm64

echo "===== Compiling Siv3D test application ====="

runLogged "$workspace/logs/siv3d-application.log" \
	xcodebuild "${siv3dFlags[@]}" \
	-target Siv3D-Test \
	'OTHER_LDFLAGS=$(inherited) "$(SRCROOT)/../../libraries/macOS/opencv/libopencv_calib3d.a" "$(SRCROOT)/../../libraries/macOS/opencv/libopencv_features2d.a" "$(SRCROOT)/../../libraries/macOS/opencv/libopencv_flann.a"' \
	build

verifyApplication \
	"$workspace/products/siv3d/Siv3D-Test.app/Contents/MacOS/Siv3D-Test"

echo "===== Preparing Egaroucid source ====="

git -C "$egaroucidRepository" worktree add \
	--detach "$workspace/egaroucid" "$egaroucidBase"

(
	cd "$workspace/egaroucid"

	mkdir -p Egaroucid-arm64.xcodeproj

	cp "$snapshot/projects/Egaroucid-arm64.pbxproj" \
		Egaroucid-arm64.xcodeproj/project.pbxproj

	plutil -lint Egaroucid-arm64.xcodeproj/project.pbxproj
)

echo "===== Compiling Egaroucid ====="

runLogged "$workspace/logs/egaroucid-application.log" \
	xcodebuild \
	-project "$workspace/egaroucid/Egaroucid-arm64.xcodeproj" \
	-target Egaroucid \
	"${commonFlags[@]}" \
	EXCLUDED_ARCHS="" \
	CLANG_CXX_LANGUAGE_STANDARD=c++20 \
	"SYMROOT=$workspace/builds/egaroucid/products" \
	"OBJROOT=$workspace/builds/egaroucid/objects" \
	"CONFIGURATION_BUILD_DIR=$workspace/products/egaroucid" \
	'OTHER_LDFLAGS=$(inherited) "$(SRCROOT)/../libraries/macOS/opencv/libopencv_calib3d.a" "$(SRCROOT)/../libraries/macOS/opencv/libopencv_features2d.a" "$(SRCROOT)/../libraries/macOS/opencv/libopencv_flann.a"' \
	build

app="$workspace/products/egaroucid/Egaroucid.app"

verifyApplication "$app/Contents/MacOS/Egaroucid"

git -C "$workspace/egaroucid" diff --exit-code HEAD

codesign --force --sign - "$app"
codesign --verify --strict --verbose=2 "$app"

echo
echo "===== Unified ARM64 build complete ====="
echo "Application: $app"
echo "Build logs: $workspace/logs"
echo "Unified ARM64 build: PASSED"
