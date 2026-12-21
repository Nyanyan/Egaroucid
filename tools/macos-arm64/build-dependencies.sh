set -euo pipefail

export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
export LC_ALL=C

workspace="$1"
sources="$workspace/sources"
builds="$workspace/builds"
prefix="$workspace/install"
libraries="$workspace/libraries/macOS"
jobs="$(sysctl -n hw.ncpu)"

export CC="$(xcrun --find clang)"
export CXX="$(xcrun --find clang++)"

commonFlags=(
	-DCMAKE_POLICY_VERSION_MINIMUM=3.5
	-DCMAKE_BUILD_TYPE=Release
	-DCMAKE_OSX_ARCHITECTURES=arm64
	-DCMAKE_OSX_DEPLOYMENT_TARGET=12.0
	"-DCMAKE_OSX_SYSROOT=$SDKROOT"
	"-DCMAKE_INSTALL_PREFIX=$prefix"
)

nativeFlags=(
	-arch arm64
	-mmacosx-version-min=12.0
	-isysroot "$SDKROOT"
)

stageArchive()
{
	local source="$1"
	local destination="$libraries/$2"

	test -f "$source"
	test "$(lipo -archs "$source")" = arm64

	mkdir -p "$(dirname "$destination")"
	cp "$source" "$destination"

	echo "Staged: $destination"
	lipo -info "$destination"
}

buildCMake()
{
	local name="$1"
	shift

	cmake \
		-S "$sources/$name" \
		-B "$builds/$name" \
		"${commonFlags[@]}" \
		"$@"

	cmake --build "$builds/$name" --parallel "$jobs"
	cmake --install "$builds/$name"
}

buildZlib()
{
	echo "===== zlib 1.2.11 ====="

	(
		cd "$sources/zlib"

		CFLAGS="-O3 -arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT" \
		LDFLAGS="-arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT" \
			./configure --static --prefix="$prefix"

		make -j"$jobs"
		make test
		make install
	)

	stageArchive "$prefix/lib/libz.a" "zlib/libzlib.a"

	echo "zlib: PASSED"
}

buildLibpng()
{
	echo "===== libpng 1.6.37 ====="

	buildCMake libpng \
		-DPNG_SHARED=OFF \
		-DPNG_STATIC=ON \
		-DPNG_TESTS=OFF \
		-DPNG_ARM_NEON=on \
		"-DZLIB_LIBRARY=$prefix/lib/libz.a" \
		"-DZLIB_INCLUDE_DIR=$prefix/include"

	"$CC" \
		"${nativeFlags[@]}" \
		-I"$sources/libpng" \
		-I"$builds/libpng" \
		"$sources/libpng/pngtest.c" \
		"$prefix/lib/libpng16.a" \
		"$prefix/lib/libz.a" \
		-o "$builds/libpng/pngtest-native"

	(
		cd "$builds/libpng"
		./pngtest-native "$sources/libpng/pngtest.png"
	)

	stageArchive "$prefix/lib/libpng16.a" "libpng/libpng16.a"

	echo "libpng: PASSED"
}

buildLibjpeg()
{
	echo "===== libjpeg-turbo 2.1.0 ====="

	buildCMake libjpeg-turbo \
		-DENABLE_SHARED=OFF \
		-DENABLE_STATIC=ON \
		-DWITH_TURBOJPEG=ON \
		-DWITH_SIMD=ON \
		-DREQUIRE_SIMD=ON \
		-DFLOATTEST=no-fp-contract \
		-DCMAKE_C_FLAGS=-ffp-contract=off

	ctest \
		--test-dir "$builds/libjpeg-turbo" \
		--output-on-failure \
		--parallel "$jobs"

	stageArchive \
		"$prefix/lib/libturbojpeg.a" \
		"libjpeg-turbo/libturbojpeg.a"

	echo "libjpeg-turbo: PASSED"
}


buildLibtiff()
{
	echo "===== libtiff 4.3.0 ====="

	buildCMake libtiff \
		-DBUILD_SHARED_LIBS=OFF \
		-Dzlib=ON \
		-Dpixarlog=ON \
		-Dlibdeflate=OFF \
		-Djpeg=OFF \
		-Dold-jpeg=OFF \
		-Djpeg12=OFF \
		-Djbig=OFF \
		-Dlerc=OFF \
		-Dlzma=OFF \
		-Dzstd=OFF \
		-Dwebp=OFF \
		-Dcxx=OFF \
		-DCMAKE_DISABLE_FIND_PACKAGE_OpenGL=ON \
		-DCMAKE_DISABLE_FIND_PACKAGE_GLUT=ON \
		"-DZLIB_LIBRARY=$prefix/lib/libz.a" \
		"-DZLIB_INCLUDE_DIR=$prefix/include"

	ctest \
		--test-dir "$builds/libtiff" \
		--output-on-failure \
		--parallel "$jobs"

	stageArchive "$prefix/lib/libtiff.a" "libtiff/libtiff.a"

	echo "libtiff: PASSED"
}

buildLibwebp()
{
	echo "===== libwebp 1.2.0 ====="

	buildCMake libwebp \
		-DBUILD_SHARED_LIBS=OFF \
		-DWEBP_ENABLE_SIMD=ON \
		-DWEBP_BUILD_ANIM_UTILS=OFF \
		-DWEBP_BUILD_CWEBP=OFF \
		-DWEBP_BUILD_DWEBP=OFF \
		-DWEBP_BUILD_GIF2WEBP=OFF \
		-DWEBP_BUILD_IMG2WEBP=OFF \
		-DWEBP_BUILD_VWEBP=OFF \
		-DWEBP_BUILD_WEBPINFO=OFF \
		-DWEBP_BUILD_WEBPMUX=OFF \
		-DWEBP_BUILD_EXTRAS=OFF \
		-DCMAKE_DISABLE_FIND_PACKAGE_OpenGL=ON \
		-DCMAKE_DISABLE_FIND_PACKAGE_PNG=ON \
		-DCMAKE_DISABLE_FIND_PACKAGE_JPEG=ON \
		-DCMAKE_DISABLE_FIND_PACKAGE_TIFF=ON \
		-DCMAKE_DISABLE_FIND_PACKAGE_GIF=ON

	cat > "$builds/libwebp/native-test.c" <<'C'
#include <webp/encode.h>
#include <webp/decode.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
	uint8_t pixels[64];

	for (int i = 0; i < 16; ++i)
	{
		pixels[i * 4] = i * 16;
		pixels[i * 4 + 1] = 255 - i * 16;
		pixels[i * 4 + 2] = i * 8;
		pixels[i * 4 + 3] = 32 + i * 12;
	}

	assert(WebPGetEncoderVersion() == 0x010200);
	assert(WebPGetDecoderVersion() == 0x010200);

	uint8_t* encoded = NULL;
	int width = 0;
	int height = 0;

	size_t size = WebPEncodeLosslessRGBA(
		pixels, 4, 4, 16, &encoded
	);

	assert(size > 0 && encoded);

	uint8_t* decoded = WebPDecodeRGBA(
		encoded, size, &width, &height
	);

	assert(decoded);
	assert(width == 4 && height == 4);
	assert(memcmp(pixels, decoded, sizeof(pixels)) == 0);

	WebPFree(decoded);
	WebPFree(encoded);

	puts("WebP lossless RGBA round trip: PASSED");

	encoded = NULL;

	size = WebPEncodeRGBA(
		pixels, 4, 4, 16, 80.0f, &encoded
	);

	assert(size > 0 && encoded);

	decoded = WebPDecodeRGBA(
		encoded, size, &width, &height
	);

	assert(decoded);
	assert(width == 4 && height == 4);

	for (int i = 0; i < 16; ++i)
	{
		assert(decoded[i * 4 + 3] == pixels[i * 4 + 3]);
	}

	WebPFree(decoded);
	WebPFree(encoded);

	puts("WebP lossy RGBA and alpha preservation: PASSED");

	return 0;
}
C

	"$CC" \
		"${nativeFlags[@]}" \
		-I"$prefix/include" \
		"$builds/libwebp/native-test.c" \
		"$prefix/lib/libwebp.a" \
		-o "$builds/libwebp/native-test"

	"$builds/libwebp/native-test"

	stageArchive "$prefix/lib/libwebp.a" "libwebp/libwebp.a"

	echo "libwebp: PASSED"
}

buildGiflib()
{
	echo "===== GIFLib 5.2.1 ====="

	mkdir -p "$builds/giflib"

	(
		cd "$sources/giflib"

		make -j"$jobs" \
			libgif.a quantize.o \
			CC="$CC" \
			AR="$(xcrun --find ar)" \
			CFLAGS="-std=gnu99 -O3 -fPIC -arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT"

		"$(xcrun --find ar)" rcs libgif.a quantize.o

		cp libgif.a "$prefix/lib/libgif.a"
		cp gif_lib.h "$prefix/include/gif_lib.h"
	)

	cat > "$builds/giflib/native-test.c" <<'C'
#include <gif_lib.h>

int
GifQuantizeBuffer(unsigned int Width,
               unsigned int Height,
               int *ColorMapSize,
               GifByteType * RedInput,
               GifByteType * GreenInput,
               GifByteType * BlueInput,
               GifByteType * OutputBuffer,
               GifColorType * OutputColorMap);
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char** argv)
{
	assert(argc == 2);

	GifColorType palette[4] = {
		{0, 0, 0},
		{255, 0, 0},
		{0, 255, 0},
		{0, 0, 255}
	};

	GifByteType pixels[16];
	GifByteType red[16];
	GifByteType green[16];
	GifByteType blue[16];
	GifByteType quantized[16];

	for (int i = 0; i < 16; ++i)
	{
		pixels[i] = i % 4;
		red[i] = palette[pixels[i]].Red;
		green[i] = palette[pixels[i]].Green;
		blue[i] = palette[pixels[i]].Blue;
	}

	GifColorType quantizedPalette[256];
	int colorCount = 4;

	assert(GifQuantizeBuffer(
		4, 4, &colorCount,
		red, green, blue,
		quantized, quantizedPalette
	) == GIF_OK);

	assert(colorCount == 4);

	for (int i = 0; i < 16; ++i)
	{
		GifColorType color = quantizedPalette[quantized[i]];

		assert(abs(color.Red - red[i]) <= 7);
		assert(abs(color.Green - green[i]) <= 7);
		assert(abs(color.Blue - blue[i]) <= 7);
	}

	puts("GIF quantization: PASSED");

	int error = 0;

	ColorMapObject* map = GifMakeMapObject(4, palette);
	assert(map);

	GifFileType* writer = EGifOpenFileName(argv[1], 0, &error);
	assert(writer);

	assert(EGifPutScreenDesc(writer, 4, 4, 2, 0, map) == GIF_OK);
	assert(EGifPutImageDesc(writer, 0, 0, 4, 4, 0, NULL) == GIF_OK);

	for (int y = 0; y < 4; ++y)
	{
		assert(EGifPutLine(writer, pixels + y * 4, 4) == GIF_OK);
	}

	assert(EGifCloseFile(writer, &error) == GIF_OK);

	GifFreeMapObject(map);

	GifFileType* reader = DGifOpenFileName(argv[1], &error);
	assert(reader);

	assert(DGifSlurp(reader) == GIF_OK);
	assert(reader->SWidth == 4);
	assert(reader->SHeight == 4);
	assert(reader->ImageCount == 1);

	assert(reader->SColorMap);
	assert(reader->SColorMap->ColorCount == 4);

	for (int i = 0; i < 4; ++i)
	{
		GifColorType color = reader->SColorMap->Colors[i];

		assert(color.Red == palette[i].Red);
		assert(color.Green == palette[i].Green);
		assert(color.Blue == palette[i].Blue);
	}

	assert(memcmp(
		reader->SavedImages[0].RasterBits,
		pixels,
		sizeof(pixels)
	) == 0);

	assert(DGifCloseFile(reader, &error) == GIF_OK);

	puts("GIF encoding and decoding: PASSED");

	return 0;
}
C

	"$CC" \
		"${nativeFlags[@]}" \
		-I"$prefix/include" \
		"$builds/giflib/native-test.c" \
		"$prefix/lib/libgif.a" \
		-o "$builds/giflib/native-test"

	"$builds/giflib/native-test" "$builds/giflib/roundtrip.gif"

	stageArchive "$prefix/lib/libgif.a" "libgif/liblibgif.a"

	echo "GIFLib: PASSED"
}


buildFreetype()
{
	echo "===== FreeType 2.10.4 ====="

	buildCMake freetype \
		-DBUILD_SHARED_LIBS=OFF \
		-DFT_WITH_ZLIB=ON \
		-DFT_WITH_PNG=ON \
		-DCMAKE_DISABLE_FIND_PACKAGE_BZip2=TRUE \
		-DCMAKE_DISABLE_FIND_PACKAGE_HarfBuzz=TRUE \
		-DCMAKE_DISABLE_FIND_PACKAGE_BrotliDec=TRUE \
		"-DZLIB_LIBRARY=$prefix/lib/libz.a" \
		"-DZLIB_INCLUDE_DIR=$prefix/include" \
		"-DPNG_LIBRARY=$prefix/lib/libpng16.a" \
		"-DPNG_PNG_INCLUDE_DIR=$prefix/include"

	cat > "$builds/freetype/native-test.c" <<'C'
#include <ft2build.h>
#include FT_FREETYPE_H
#include <assert.h>
#include <stdio.h>

int main(int argc, char** argv)
{
	assert(argc == 2);

	FT_Library library;
	FT_Face face;

	assert(FT_Init_FreeType(&library) == 0);
	assert(FT_New_Face(library, argv[1], 0, &face) == 0);

	FT_Int major, minor, patch;

	FT_Library_Version(library, &major, &minor, &patch);

	assert(major == 2 && minor == 10 && patch == 4);
	assert(FT_Set_Pixel_Sizes(face, 0, 32) == 0);

	const FT_ULong characters[] = {
		0x0041, 0x65E5, 0x672C, 0x8A9E, 0x3042, 0x30AB
	};

	for (unsigned int i = 0; i < 6; ++i)
	{
		assert(FT_Get_Char_Index(face, characters[i]) != 0);

		assert(FT_Load_Char(
			face, characters[i], FT_LOAD_RENDER
		) == 0);

		assert(face->glyph->bitmap.width > 0);
		assert(face->glyph->bitmap.rows > 0);
		assert(face->glyph->bitmap.buffer != NULL);

		printf("Glyph U+%04lX: PASSED\n", characters[i]);
	}

	assert(FT_Done_Face(face) == 0);
	assert(FT_Done_FreeType(library) == 0);

	puts("FreeType glyph rasterisation: PASSED");

	return 0;
}
C

	"$CC" \
		"${nativeFlags[@]}" \
		-I"$prefix/include/freetype2" \
		"$builds/freetype/native-test.c" \
		"$prefix/lib/libfreetype.a" \
		"$prefix/lib/libpng16.a" \
		"$prefix/lib/libz.a" \
		-o "$builds/freetype/native-test"

	"$builds/freetype/native-test" \
		/System/Library/Fonts/AppleSDGothicNeo.ttc

	stageArchive \
		"$prefix/lib/libfreetype.a" \
		"freetype/libfreetype.a"

	echo "FreeType: PASSED"
}

buildHarfbuzz()
{
	echo "===== HarfBuzz 4.3.0 ====="

	buildCMake harfbuzz \
		-DBUILD_SHARED_LIBS=OFF \
		-DHB_HAVE_FREETYPE=ON \
		-DHB_HAVE_CORETEXT=ON \
		-DHB_HAVE_GRAPHITE2=OFF \
		-DHB_HAVE_GLIB=OFF \
		-DHB_HAVE_ICU=OFF \
		-DHB_HAVE_GOBJECT=OFF \
		-DHB_HAVE_INTROSPECTION=OFF \
		-DHB_BUILD_UTILS=OFF \
		-DHB_BUILD_SUBSET=OFF \
		"-DFREETYPE_LIBRARY:STRING=$prefix/lib/libfreetype.a;$prefix/lib/libpng16.a;$prefix/lib/libz.a" \
		"-DFREETYPE_INCLUDE_DIR_ft2build=$prefix/include/freetype2" \
		"-DFREETYPE_INCLUDE_DIR_freetype2=$prefix/include/freetype2"

	cat > "$builds/harfbuzz/native-test.cpp" <<'CPP'
#include <hb.h>
#include <hb-ft.h>
#include <hb-coretext.h>
#include <cassert>
#include <iostream>

static void testShaping(hb_font_t* font, const char* shaper)
{
	hb_buffer_t* buffer = hb_buffer_create();

	hb_buffer_add_utf8(buffer, "日本語", -1, 0, -1);
	hb_buffer_set_direction(buffer, HB_DIRECTION_LTR);
	hb_buffer_set_script(buffer, HB_SCRIPT_HAN);
	hb_buffer_set_language(
		buffer, hb_language_from_string("ja", -1)
	);

	const char* shapers[] = {shaper, nullptr};

	assert(hb_shape_full(
		font, buffer, nullptr, 0, shapers
	));

	assert(hb_buffer_get_content_type(buffer)
		== HB_BUFFER_CONTENT_TYPE_GLYPHS);

	unsigned int count = 0;

	const auto* glyphs =
		hb_buffer_get_glyph_infos(buffer, &count);

	const auto* positions =
		hb_buffer_get_glyph_positions(buffer, nullptr);

	assert(count == 3);

	for (unsigned int i = 0; i < count; ++i)
	{
		assert(glyphs[i].codepoint != 0);
		assert(positions[i].x_advance > 0);
	}

	hb_buffer_destroy(buffer);

	std::cout << shaper
		<< " Japanese shaping: PASSED\n";
}

static void testOutline(hb_font_t* font)
{
	hb_codepoint_t glyph = 0;

	assert(hb_font_get_nominal_glyph(
		font, 0x65E5, &glyph
	));

	assert(glyph != 0);

	auto* functions = hb_draw_funcs_create();

	hb_draw_funcs_set_move_to_func(
		functions,
		[](hb_draw_funcs_t*, void* data,
			hb_draw_state_t*, float, float, void*)
		{
			++*static_cast<unsigned int*>(data);
		},
		nullptr, nullptr
	);

	hb_draw_funcs_set_line_to_func(
		functions,
		[](hb_draw_funcs_t*, void* data,
			hb_draw_state_t*, float, float, void*)
		{
			++*static_cast<unsigned int*>(data);
		},
		nullptr, nullptr
	);

	hb_draw_funcs_set_quadratic_to_func(
		functions,
		[](hb_draw_funcs_t*, void* data,
			hb_draw_state_t*, float, float,
			float, float, void*)
		{
			++*static_cast<unsigned int*>(data);
		},
		nullptr, nullptr
	);

	hb_draw_funcs_set_cubic_to_func(
		functions,
		[](hb_draw_funcs_t*, void* data,
			hb_draw_state_t*, float, float,
			float, float, float, float, void*)
		{
			++*static_cast<unsigned int*>(data);
		},
		nullptr, nullptr
	);

	hb_draw_funcs_set_close_path_func(
		functions,
		[](hb_draw_funcs_t*, void* data,
			hb_draw_state_t*, void*)
		{
			++*static_cast<unsigned int*>(data);
		},
		nullptr, nullptr
	);

	unsigned int operations = 0;

	hb_font_get_glyph_shape(
		font, glyph, functions, &operations
	);

	assert(operations > 0);

	hb_draw_funcs_destroy(functions);

	std::cout << "Glyph outline: "
		<< operations << " operations, PASSED\n";
}

int main(int argc, char** argv)
{
	assert(argc == 2);

	unsigned int major, minor, patch;

	hb_version(&major, &minor, &patch);

	assert(major == 4 && minor == 3 && patch == 0);

	FT_Library library;
	FT_Face face;

	assert(FT_Init_FreeType(&library) == 0);
	assert(FT_New_Face(library, argv[1], 0, &face) == 0);
	assert(FT_Set_Pixel_Sizes(face, 0, 32) == 0);

	hb_font_t* font = hb_ft_font_create_referenced(face);

	assert(font != hb_font_get_empty());

	testShaping(font, "ot");
	testOutline(font);

	hb_font_destroy(font);

	hb_face_t* cached = hb_ft_face_create_cached(face);
	hb_face_t* cachedAgain = hb_ft_face_create_cached(face);

	assert(cached == cachedAgain);

	hb_face_destroy(cachedAgain);
	hb_face_destroy(cached);

	assert(FT_Done_Face(face) == 0);

	std::cout << "Cached face finalisation: PASSED\n";

	hb_blob_t* blob = hb_blob_create_from_file(argv[1]);

	assert(hb_blob_get_length(blob) > 0);

	hb_face_t* memoryFace = hb_face_create(blob, 0);
	hb_font_t* memoryFont = hb_font_create(memoryFace);

	hb_ft_font_set_funcs(memoryFont);

	assert(hb_ft_font_get_face(memoryFont) != nullptr);

	testShaping(memoryFont, "ot");
	testOutline(memoryFont);

	hb_font_destroy(memoryFont);
	hb_face_destroy(memoryFace);
	hb_blob_destroy(blob);

	std::cout << "Memory-backed face finalisation: PASSED\n";

	CTFontRef ctFont = CTFontCreateWithName(
		CFSTR("AppleSDGothicNeo-Regular"), 32.0, nullptr
	);

	assert(ctFont != nullptr);

	hb_font_t* ctHarfBuzzFont =
		hb_coretext_font_create(ctFont);

	assert(ctHarfBuzzFont != hb_font_get_empty());

	testShaping(ctHarfBuzzFont, "coretext");

	hb_font_destroy(ctHarfBuzzFont);
	CFRelease(ctFont);

	assert(FT_Done_FreeType(library) == 0);

	std::cout << "HarfBuzz functional tests: PASSED\n";
}
CPP

	"$CXX" \
		-std=c++17 \
		"${nativeFlags[@]}" \
		-I"$prefix/include/harfbuzz" \
		-I"$prefix/include/freetype2" \
		"$builds/harfbuzz/native-test.cpp" \
		"$prefix/lib/libharfbuzz.a" \
		"$prefix/lib/libfreetype.a" \
		"$prefix/lib/libpng16.a" \
		"$prefix/lib/libz.a" \
		-framework CoreText \
		-framework CoreGraphics \
		-framework CoreFoundation \
		-framework ApplicationServices \
		-o "$builds/harfbuzz/native-test"

	"$builds/harfbuzz/native-test" \
		/System/Library/Fonts/AppleSDGothicNeo.ttc

	stageArchive \
		"$prefix/lib/libharfbuzz.a" \
		"harfbuzz/libharfbuzz.a"

	echo "HarfBuzz: PASSED"
}


buildOpus()
{
	echo "===== Opus 1.3.1 ====="

	(
		cd "$sources/opus"

		CFLAGS="-std=gnu99 -O3 -arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT" \
		LDFLAGS="-arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT" \
		ARM_NEON_INTR_CFLAGS="" \
			./configure \
				--build=aarch64-apple-darwin \
				--host=aarch64-apple-darwin \
				--prefix="$prefix" \
				--enable-static \
				--disable-shared \
				--disable-fixed-point \
				--enable-float-api \
				--enable-intrinsics \
				--without-NE10

		make -j"$jobs"
		make check
		make install
	)

	stageArchive "$prefix/lib/libopus.a" "opus/libopus.a"

	echo "Opus: PASSED"
}

buildBoost()
{
	echo "===== Boost Filesystem 1.83.0 ====="

	mkdir -p "$builds/boost"

	(
		cd "$sources/boost"

		export PATH="$(dirname "$CC"):$PATH"

		./bootstrap.sh \
			--with-toolset=clang \
			--with-libraries=filesystem

		./b2 \
			--with-filesystem \
			--layout=system \
			--build-dir="$builds/boost/objects" \
			--stagedir="$builds/boost/stage" \
			-j"$jobs" \
			toolset=clang \
			target-os=darwin \
			architecture=arm \
			address-model=64 \
			cxxstd=20 \
			variant=release \
			threading=multi \
			link=static \
			runtime-link=shared \
			"cxxflags=-arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT" \
			"linkflags=-arch arm64 -mmacosx-version-min=12.0 -isysroot $SDKROOT" \
			stage
	)

	cp "$builds/boost/stage/lib/libboost_filesystem.a" \
		"$prefix/lib/libboost_filesystem.a"

	cat > "$builds/boost/native-test.cpp" <<'CPP'
#include <boost/filesystem.hpp>
#include <boost/version.hpp>
#include <cassert>
#include <fstream>
#include <iostream>
#include <string>

namespace fs = boost::filesystem;

int main(int argc, char** argv)
{
	assert(argc == 2);
	assert(BOOST_VERSION == 108300);

	const fs::path root =
		fs::path(argv[1]) / fs::unique_path("test-%%%%-%%%%-%%%%");

	assert(fs::create_directory(root));

	const fs::path directory = root / "日本語";

	assert(fs::create_directory(directory));
	assert(fs::is_directory(directory));

	std::cout << "Japanese directory creation: PASSED\n";

	const fs::path original = directory / "original.txt";

	{
		std::ofstream stream(original.string());
		assert(stream);
		stream << "Egaroucid ARM64";
		assert(stream.good());
	}

	assert(fs::is_regular_file(original));

	std::cout << "File creation: PASSED\n";

	assert(fs::file_size(original) == 15);

	std::cout << "File size: PASSED\n";

	const fs::path renamed = directory / "renamed.txt";

	fs::rename(original, renamed);

	assert(!fs::exists(original));
	assert(fs::exists(renamed));

	std::cout << "File rename: PASSED\n";

	const fs::path copied = directory / "copied.txt";

	assert(fs::copy_file(renamed, copied));

	{
		std::ifstream stream(copied.string());
		std::string content;

		std::getline(stream, content);

		assert(content == "Egaroucid ARM64");
	}

	std::cout << "File copying: PASSED\n";

	const fs::path link = directory / "link.txt";

	fs::create_symlink(renamed.filename(), link);

	assert(fs::is_symlink(fs::symlink_status(link)));
	assert(fs::equivalent(link, renamed));

	std::cout << "Symbolic links: PASSED\n";

	unsigned int count = 0;

	for (const auto& entry : fs::directory_iterator(directory))
	{
		assert(fs::exists(entry.path()));
		++count;
	}

	assert(count == 3);

	std::cout << "Directory iteration: PASSED\n";

	assert(fs::canonical(link) == fs::canonical(renamed));

	std::cout << "Canonical paths: PASSED\n";

	assert(fs::remove_all(root) == 5);
	assert(!fs::exists(root));

	std::cout << "Recursive removal: PASSED\n";
	std::cout << "Boost Filesystem functional tests: PASSED\n";
}
CPP

	"$CXX" \
		-std=c++20 \
		"${nativeFlags[@]}" \
		-I"$sources/boost" \
		"$builds/boost/native-test.cpp" \
		"$prefix/lib/libboost_filesystem.a" \
		-o "$builds/boost/native-test"

	"$builds/boost/native-test" "$builds/boost"

	stageArchive \
		"$prefix/lib/libboost_filesystem.a" \
		"boost/libboost_filesystem.a"

	echo "Boost Filesystem: PASSED"
}


buildOpenCV()
{
	echo "===== OpenCV 4.5.1 ====="

	local jobs=4

	buildCMake opencv \
		-DCMAKE_CXX_STANDARD=11 \
		-DBUILD_SHARED_LIBS=OFF \
		-DBUILD_LIST=core,imgproc,imgcodecs,photo,videoio,objdetect \
		-DCPU_BASELINE=NEON \
		-DCPU_DISPATCH= \
		-DENABLE_PRECOMPILED_HEADERS=OFF \
		-DBUILD_TESTS=OFF \
		-DBUILD_PERF_TESTS=OFF \
		-DBUILD_EXAMPLES=OFF \
		-DBUILD_DOCS=OFF \
		-DBUILD_opencv_apps=OFF \
		-DBUILD_opencv_python2=OFF \
		-DBUILD_opencv_python3=OFF \
		-DBUILD_JAVA=OFF \
		-DBUILD_ZLIB=OFF \
		"-DZLIB_LIBRARY=$prefix/lib/libz.a" \
		"-DZLIB_INCLUDE_DIR=$prefix/include" \
		-DWITH_AVFOUNDATION=ON \
		-DWITH_FFMPEG=OFF \
		-DWITH_GSTREAMER=OFF \
		-DWITH_1394=OFF \
		-DWITH_JPEG=OFF \
		-DWITH_PNG=OFF \
		-DWITH_TIFF=OFF \
		-DWITH_WEBP=OFF \
		-DWITH_JASPER=OFF \
		-DWITH_OPENJPEG=OFF \
		-DWITH_OPENEXR=OFF \
		-DWITH_IMGCODEC_HDR=OFF \
		-DWITH_IMGCODEC_SUNRASTER=OFF \
		-DWITH_IMGCODEC_PXM=OFF \
		-DWITH_IMGCODEC_PFM=OFF \
		-DWITH_CAROTENE=OFF \
		-DWITH_IPP=OFF \
		-DWITH_ITT=OFF \
		-DWITH_QUIRC=OFF \
		-DWITH_PROTOBUF=OFF \
		-DWITH_EIGEN=OFF \
		-DWITH_LAPACK=OFF \
		-DWITH_OPENCL=OFF \
		-DWITH_OPENGL=OFF \
		-DWITH_TBB=OFF \
		-DWITH_OPENMP=OFF \
		-DWITH_VTK=OFF \
		-DWITH_CUDA=OFF

	cat > "$builds/opencv/native-test.cpp" <<'CPP'
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/photo.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/videoio.hpp>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

int main(int argc, char** argv)
{
	assert(argc == 3);
	assert(cv::getVersionString() == "4.5.1");

	std::cout << "OpenCV version: "
		<< cv::getVersionString() << '\n';

	assert(cv::checkHardwareSupport(CV_CPU_NEON));

	std::cout << "ARM NEON support: PASSED\n";

	cv::Mat a = cv::Mat::ones(8, 8, CV_32F);
	cv::Mat b = a * 3.0;
	cv::Mat sum = a + b;

	assert(cv::sum(sum)[0] == 256.0);

	std::cout << "Matrix arithmetic: PASSED\n";

	cv::Mat image(
		64, 64, CV_8UC3, cv::Scalar(10, 20, 30)
	);

	cv::Mat grey;

	cv::cvtColor(image, grey, cv::COLOR_BGR2GRAY);

	assert(grey.type() == CV_8UC1);
	assert(grey.at<unsigned char>(0, 0) == 22);

	std::cout << "Colour conversion: PASSED\n";

	cv::Mat resized;

	cv::resize(image, resized, cv::Size(32, 32));

	assert(resized.cols == 32);
	assert(resized.rows == 32);

	assert(resized.at<cv::Vec3b>(0, 0)
		== cv::Vec3b(10, 20, 30));

	std::cout << "Image resizing: PASSED\n";

	std::vector<unsigned char> encoded;

	assert(cv::imencode(".bmp", image, encoded));

	cv::Mat decoded = cv::imdecode(
		encoded, cv::IMREAD_COLOR
	);

	assert(decoded.size() == image.size());
	assert(decoded.type() == image.type());

	assert(cv::norm(image, decoded, cv::NORM_INF) == 0);

	std::cout << "BMP encoding and decoding: PASSED\n";

	assert(!cv::haveImageWriter(".png"));

	std::cout << "Original PNG codec configuration: PASSED\n";

	cv::Mat damaged(
		32, 32, CV_8UC3, cv::Scalar(100, 100, 100)
	);

	cv::Mat mask = cv::Mat::zeros(32, 32, CV_8UC1);

	damaged.at<cv::Vec3b>(16, 16) = cv::Vec3b(0, 0, 0);
	mask.at<unsigned char>(16, 16) = 255;

	cv::Mat repaired;

	cv::inpaint(
		damaged, mask, repaired, 3.0, cv::INPAINT_TELEA
	);

	const auto pixel = repaired.at<cv::Vec3b>(16, 16);

	for (int channel = 0; channel < 3; ++channel)
	{
		assert(std::abs(
			static_cast<int>(pixel[channel]) - 100
		) <= 20);
	}

	std::cout << "Image inpainting: PASSED\n";

	cv::CascadeClassifier classifier;

	assert(classifier.load(argv[1]));
	assert(!classifier.empty());

	cv::Mat blank = cv::Mat::zeros(128, 128, CV_8UC1);
	std::vector<cv::Rect> detections;

	classifier.detectMultiScale(blank, detections);

	assert(detections.empty());

	std::cout << "Object detection: PASSED\n";

	std::remove(argv[2]);

	const cv::Size frameSize(160, 120);

	cv::VideoWriter writer(
		argv[2],
		cv::CAP_AVFOUNDATION,
		cv::VideoWriter::fourcc('a', 'v', 'c', '1'),
		24.0,
		frameSize,
		true
	);

	assert(writer.isOpened());
	assert(writer.getBackendName() == "AVFOUNDATION");

	for (int i = 0; i < 24; ++i)
	{
		const int intensity = 30 + i * 6;

		cv::Mat frame(
			frameSize,
			CV_8UC3,
			cv::Scalar(intensity, intensity, intensity)
		);

		writer.write(frame);
	}

	writer.release();

	std::cout << "AVFoundation H.264 encoding: PASSED\n";

	cv::VideoCapture capture(
		argv[2], cv::CAP_AVFOUNDATION
	);

	assert(capture.isOpened());
	assert(capture.getBackendName() == "AVFOUNDATION");

	cv::Mat frame;
	int frames = 0;

	while (capture.read(frame))
	{
		assert(!frame.empty());
		assert(frame.size() == frameSize);
		assert(frame.type() == CV_8UC3);

		const auto mean = cv::mean(frame);
		const double expected = 30 + frames * 6;

		for (int channel = 0; channel < 3; ++channel)
		{
			assert(std::abs(
				mean[channel] - expected
			) <= 12.0);
		}

		++frames;
	}

	capture.release();

	assert(frames == 24);

	std::cout << "AVFoundation H.264 decoding: "
		<< frames << " frames, PASSED\n";

	std::cout << "OpenCV functional tests: PASSED\n";
}
CPP

	local modules=(
		objdetect
		videoio
		photo
		imgcodecs
		calib3d
		features2d
		flann
		imgproc
		core
	)

	local archives=()

	for module in "${modules[@]}"; do
		archives+=("$prefix/lib/libopencv_${module}.a")
	done

	"$CXX" \
		-std=c++11 \
		"${nativeFlags[@]}" \
		-I"$prefix/include/opencv4" \
		"$builds/opencv/native-test.cpp" \
		"${archives[@]}" \
		"$prefix/lib/libz.a" \
		-framework Cocoa \
		-framework Accelerate \
		-framework AVFoundation \
		-framework CoreGraphics \
		-framework CoreMedia \
		-framework CoreVideo \
		-framework QuartzCore \
		-o "$builds/opencv/native-test"

	file "$builds/opencv/native-test"

	"$builds/opencv/native-test" \
		"$sources/opencv/data/haarcascades/haarcascade_frontalface_default.xml" \
		"$builds/opencv/roundtrip.mp4"

	for module in "${modules[@]}"; do
		stageArchive \
			"$prefix/lib/libopencv_${module}.a" \
			"opencv/libopencv_${module}.a"
	done

	echo "OpenCV: PASSED"
}

case "$2" in
	all)
		buildZlib
		buildLibpng
		buildLibjpeg
		buildLibtiff
		buildLibwebp
		buildGiflib
		buildFreetype
		buildHarfbuzz
		buildOpus
		buildBoost
		buildOpenCV
		;;
	opencv)
		buildOpenCV
		;;
	audio-filesystem)
		buildOpus
		buildBoost
		;;
	fonts)
		buildFreetype
		buildHarfbuzz
		;;
	giflib)
		buildGiflib
		;;
	images)
		buildLibtiff
		buildLibwebp
		buildGiflib
		;;
	compression)
		buildZlib
		buildLibpng
		buildLibjpeg
		;;
	*)
		echo "Unknown build group: $2" >&2
		exit 1
		;;
esac
