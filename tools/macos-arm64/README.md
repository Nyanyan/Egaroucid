# Experimental native macOS ARM64 build

This build procedure provides native Apple Silicon support for
Egaroucid using Siv3D 0.6.16, without Rosetta.

## Requirements

- Apple Silicon Mac
- Full Xcode installation, including the Metal toolchain
- Python 3
- CMake
- Git and standard macOS command-line build tools

Validated using an Apple M1 Max, Xcode 27.2 and CMake 4.5.1.
The configured minimum macOS deployment target is 12.0.

## Build

Run from the Egaroucid repository root:

    git clone --depth 1 --branch v0.6.16 https://github.com/Siv3D/OpenSiv3D.git "$HOME/OpenSiv3D-0.6.16"

    /bin/bash tools/macos-arm64/build-arm64.sh \
        "$HOME/egaroucid-arm64-build" \
        "$HOME/OpenSiv3D-0.6.16" \
        "$PWD"

The build workspace must not already exist.

Dependency archives are downloaded from their upstream distribution
locations and verified against the SHA-256 manifest before extraction.

An existing collection of the exact source archives may instead be
provided using EGAROUCID_ARM64_SOURCE_CACHE.

The completed application is located at:

    $HOME/egaroucid-arm64-build/products/egaroucid/Egaroucid.app

Build and test logs are retained in the workspace's logs directory.

## Implementation

The procedure rebuilds eleven third-party dependency projects and
validates 24 static archives, including five existing universal
archives from Siv3D.

Compatibility patches address ARM64 support and modern compiler
compatibility while retaining the original dependency versions.

The existing Egaroucid application source and standard build
configuration are unchanged.

Third-party source code and patches remain subject to their
respective upstream licences.

## Validation

- Native ARM64 console and GUI execution
- Independent dependency and framework reconstruction
- End-to-end automated GUI build
- Native executable architecture verification
- System-only dynamic library linkage
- Application startup and shutdown
- Human moves and complete AI self-play
- Japanese localisation and IME input
- Settings persistence

## Limitations

This is an experimental build procedure pinned to the source
revisions recorded in the manifest.

The public download procedure replaces the locally validated archive
recovery procedure and has not yet undergone an end-to-end build test.

Intel compilation with Xcode 27.2 is blocked by an existing
AngelScript assembly compiler incompatibility, also reproduced
against unmodified upstream sources.

Several original dependency versions have known security
vulnerabilities. Dependency modernisation and application-specific
security assessment remain outstanding.

The application is ad-hoc signed, not notarised. This procedure is
not intended to produce a production-ready distributable release.
