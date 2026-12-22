"""
Egaroucid GUI版 の全 PGO 構成をビルドし、配布用の名前でコピーするスクリプト
"""

import sys
import shutil
from pathlib import Path
from build_gui import PGO_CONFIGURATIONS, build_project, find_msbuild, get_build_output_path

# バージョン情報
if len(sys.argv) != 2:
    sys.exit("使用方法: python build_gui_all.py X.Y.Z")
VERSION_DOT = sys.argv[1]
VERSION = VERSION_DOT.replace('.', '_')

# ビルド構成
CONFIGURATIONS = [
    (config, "3_GUI_Portable_exes" if "_Portable" in config else "2_GUI_Installer_exes")
    for config in PGO_CONFIGURATIONS
]

# 出力先ディレクトリ
SCRIPT_DIR = Path(__file__).parent


def ensure_output_dir(output_dir):
    """出力ディレクトリを作成"""
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"出力ディレクトリ: {output_dir}")


def release_filename(configuration):
    """インストーラーと配布物のファイル名には _PGO を付けない"""
    return f"Egaroucid_{VERSION}_{configuration.removesuffix('_PGO')}.exe"


def copy_release_exe(configuration, output_dir):
    """ビルド成果物を配布用の名前でコピー"""
    source_path = get_build_output_path(configuration)
    
    if not source_path.exists():
        print(f"エラー: ビルド成果物が見つかりません: {source_path}")
        return False
    
    # 新しいファイル名を生成
    new_filename = release_filename(configuration)
    dest_path = output_dir / new_filename
    
    # ファイルをコピー
    try:
        shutil.copy2(source_path, dest_path)
        print(f"[OK] コピー完了: {new_filename}")
        print(f"  サイズ: {dest_path.stat().st_size:,} bytes")
        return True
    except Exception as e:
        print(f"エラー: ファイルのコピーに失敗: {e}")
        return False


def build_all():
    """すべての構成でビルド"""
    # MSBuild の存在確認
    msbuild_path = find_msbuild()
    if not msbuild_path:
        print("エラー: MSBuild.exe が見つかりません。")
        print("Visual Studio がインストールされているか確認してください。")
        return False
    
    print(f"MSBuild: {msbuild_path}")
    print(f"バージョン: {VERSION}")
    print(f"ビルド構成: {', '.join([c[0] for c in CONFIGURATIONS])}")
    print("=" * 60)
    
    # 各構成でビルド
    success_count = 0
    failed_configs = []
    
    for i, config in enumerate(CONFIGURATIONS, 1):
        configuration_name = config[0]
        output_dir_name = config[1]
        output_dir = SCRIPT_DIR / "format_files" / output_dir_name
        
        print(f"\n[{i}/{len(CONFIGURATIONS)}] {configuration_name} のビルド開始")
        print(f"出力先: {output_dir}")
        print("-" * 60)
        
        # 出力ディレクトリを作成
        ensure_output_dir(output_dir)
        
        # リリースごとにプロファイルを再計測する
        success = build_project(configuration=configuration_name, platform="x64", clean=True, verbose=False)
        
        if success:
            if copy_release_exe(configuration_name, output_dir):
                success_count += 1
            else:
                failed_configs.append(f"{configuration_name} (コピー失敗)")
        else:
            failed_configs.append(f"{configuration_name} (ビルド失敗)")
        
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
        print("\n生成されたファイル:")
        for config in CONFIGURATIONS:
            configuration_name = config[0]
            output_dir_name = config[1]
            output_dir = SCRIPT_DIR / "format_files" / output_dir_name
            filename = release_filename(configuration_name)
            filepath = output_dir / filename
            if filepath.exists():
                print(f"  - {filename} ({filepath.stat().st_size:,} bytes) -> {output_dir}")
        return True


def main():
    print("Egaroucid GUI版 一括ビルドスクリプト")
    print("=" * 60)
    
    success = build_all()
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
