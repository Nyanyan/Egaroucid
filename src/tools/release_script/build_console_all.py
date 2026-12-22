"""
Egaroucid_for_Console の全 PGO 構成をビルドし、配布用の名前でコピーするスクリプト
"""

import argparse
import re
import sys
import shutil
from pathlib import Path
from build_console import (
    PGO_CONFIGURATIONS as CONFIGURATIONS,
    build_project, find_msbuild, get_build_output_path,
)

# 出力先ディレクトリ
SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "format_files" / "1_console_exes"


def parse_version(value):
    """バージョンを検証し、ファイル名用の表記に変換"""
    if not re.fullmatch(r"[0-9]+([._])[0-9]+\1[0-9]+", value):
        raise argparse.ArgumentTypeError("バージョンは X.Y.Z または X_Y_Z で指定してください。")
    return value.replace(".", "_")


def ensure_output_dir():
    """出力ディレクトリを作成"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"出力ディレクトリ: {OUTPUT_DIR}")


def release_filename(configuration, version):
    """配布物のファイル名には _PGO を付けない"""
    return f"Egaroucid_for_Console_{version}_{configuration.removesuffix('_PGO')}.exe"


def copy_release_exe(configuration, version):
    """ビルド成果物を配布用の名前でコピー"""
    source_path = get_build_output_path(configuration)
    
    if not source_path.exists():
        print(f"エラー: ビルド成果物が見つかりません: {source_path}")
        return False
    
    # 新しいファイル名を生成
    new_filename = release_filename(configuration, version)
    dest_path = OUTPUT_DIR / new_filename
    
    # ファイルをコピー
    try:
        shutil.copy2(source_path, dest_path)
        print(f"[OK] コピー完了: {new_filename}")
        print(f"  サイズ: {dest_path.stat().st_size:,} bytes")
        return True
    except Exception as e:
        print(f"エラー: ファイルのコピーに失敗: {e}")
        return False


def build_all(version):
    """すべての構成でビルド"""
    # MSBuild の存在確認
    msbuild_path = find_msbuild()
    if not msbuild_path:
        print("エラー: MSBuild.exe が見つかりません。")
        print("Visual Studio がインストールされているか確認してください。")
        return False
    
    print(f"MSBuild: {msbuild_path}")
    print(f"バージョン: {version.replace('_', '.')}")
    print(f"ビルド構成: {', '.join(CONFIGURATIONS)}")
    print("=" * 60)
    
    # 出力ディレクトリを作成
    ensure_output_dir()
    
    # 各構成でビルド
    success_count = 0
    failed_configs = []
    
    for i, config in enumerate(CONFIGURATIONS, 1):
        print(f"\n[{i}/{len(CONFIGURATIONS)}] {config} のビルド開始")
        print("-" * 60)
        
        # リリースごとにプロファイルを再計測する
        success = build_project(configuration=config, platform="x64", clean=True, verbose=False)
        
        if success:
            if copy_release_exe(config, version):
                success_count += 1
            else:
                failed_configs.append(f"{config} (コピー失敗)")
        else:
            failed_configs.append(f"{config} (ビルド失敗)")
        
        print("-" * 60)
    
    # 結果サマリー
    print("\n" + "=" * 60)
    print("ビルド完了")
    print("=" * 60)
    print(f"成功: {success_count}/{len(CONFIGURATIONS)}")
    
    if failed_configs:
        print(f"失敗: {len(failed_configs)}")
        for config in failed_configs:
            print(f"  - {config}")
        return False
    else:
        print("\nすべてのビルドが成功しました！")
        print(f"出力先: {OUTPUT_DIR}")
        print("\n生成されたファイル:")
        for config in CONFIGURATIONS:
            filename = release_filename(config, version)
            filepath = OUTPUT_DIR / filename
            if filepath.exists():
                print(f"  - {filename} ({filepath.stat().st_size:,} bytes)")
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Egaroucid_for_Console の全 PGO 構成をビルド"
    )
    parser.add_argument(
        "version", type=parse_version, metavar="X.Y.Z",
        help="出力ファイル名のバージョン (X.Y.Z または X_Y_Z)"
    )
    args = parser.parse_args(argv)

    print("Egaroucid_for_Console 一括ビルドスクリプト")
    print("=" * 60)
    
    success = build_all(args.version)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
