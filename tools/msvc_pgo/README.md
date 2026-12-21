# Egaroucid GUI 版の PGO ビルド

[Egaroucid.sln](../../Egaroucid.sln) を Visual Studio で開き、プラットフォームを `x64` にして、次の構成をビルドします。通常版と同じ MSVC v143、Windows SDK、Siv3D（環境変数 `SIV3D_0_6_16IME`）と `bin/resources` が必要です。

| CPU 向けの設定 | 通常版 | Portable 版 |
| --- | --- | --- |
| Generic | `Generic_PGO` | `Generic_Portable_PGO` |
| SIMD | `SIMD_PGO` | `SIMD_Portable_PGO` |
| SIMD AMD | `SIMD_AMD_PGO` | `SIMD_Portable_AMD_PGO` |
| AVX512 | `AVX512_PGO` | `AVX512_Portable_PGO` |
| AVX512 AMD | `AVX512_AMD_PGO` | `AVX512_Portable_AMD_PGO` |

出力先は `bin/Egaroucid_<構成名>.exe` です。たとえば `SIMD_PGO` を選ぶと `bin/Egaroucid_SIMD_PGO.exe` ができます。既存の `bin/Egaroucid.exe` は上書きしません。再計測する場合は「リビルド」を選びます。

## ビルド中の計測

1. GUI 版のオブジェクトを `/LTCG /GENPROFILE` でリンクします。計測用の実行ファイルだけが [探索用の main](../../src/gui/pgo_training.hpp) から起動します。ウィンドウを開かず、ユーザー設定と定石ファイルを読み書きせずに探索できます。
2. GUI 版のエンジンを初期化してから、[Console 版と同じ 16 局面](../console_pgo/positions.txt) をレベル 15、1 スレッド、定石なし、ハッシュレベル 18、乱数シード 1 で探索します。評価ファイルの読み込みを含む初期化のカウンターは除外します。画面描画やメニュー操作は計測範囲に含みません。
3. 探索で得たプロファイルを使って、同じオブジェクトを `/LTCG /USEPROFILE` でリンクします。完成版は通常どおり Siv3D の `WinMain` から起動します。

構成ごとに `Intermediate/Egaroucid/<構成名>/` に `gui.pgd`、`gui!1.pgc`、`training.log` が残ります。AMD 版も構成ごとに専用のプロファイルを収集します。Console 版とは [ビルド処理](SearchPGO.targets) と局面を共有します。

AVX-512 非対応の PC では、[Intel SDE の配置手順](../console_pgo/README.md#計測に使う-cpu) に従ってください。GUI 版も `build_Egaroucid_for_Console/IntelSDE/sde.exe` または環境変数 `PgoSde` に指定したファイルを使います。完成版を直接起動するには構成に対応した CPU が必要です。

## コマンドでのビルドと動作確認

Developer PowerShell では次のように指定できます。

```powershell
msbuild Egaroucid.sln /t:Rebuild /p:Configuration=SIMD_Portable_PGO /p:Platform=x64
pgomgr /summary Intermediate\Egaroucid\SIMD_Portable_PGO\gui.pgd
```

既存のビルドスクリプトも同じ構成名を受け付けます。Portable 版では、ユーザーの設定と分けて起動、描画、探索、正常終了を確認できます。

```powershell
python src/tools/release_script/build_gui.py -c SIMD_Portable_PGO
python src/tools/operation_check/gui.py --exe bin/Egaroucid_SIMD_Portable_PGO.exe --case startup --case search
```
