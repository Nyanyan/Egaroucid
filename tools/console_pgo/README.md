# Egaroucid for Console の PGO ビルド

GUI 版の構成と使い方は [GUI 版の PGO ビルド](../msvc_pgo/README.md) を参照してください。

Visual Studio で [Egaroucid_for_Console.sln](../../Egaroucid_for_Console.sln) を開き、プラットフォームを `x64` にして、次のいずれかの構成をビルドします。MSVC v143 の x64 ビルドツールと、通常の Console 版で使う `bin/resources` が必要です。

| 構成 | 生成するファイル |
| --- | --- |
| `Generic_PGO` | `bin/Egaroucid_for_Console_Generic_PGO.exe` |
| `SIMD_PGO` | `bin/Egaroucid_for_Console_SIMD_PGO.exe` |
| `SIMD_AMD_PGO` | `bin/Egaroucid_for_Console_SIMD_AMD_PGO.exe` |
| `AVX512_PGO` | `bin/Egaroucid_for_Console_AVX512_PGO.exe` |
| `AVX512_AMD_PGO` | `bin/Egaroucid_for_Console_AVX512_AMD_PGO.exe` |

ビルド中に計測用の実行ファイルが自動で起動します。ビルド出力に `PGO 1/3` から `PGO 3/3` までの進捗と、リンカーがプロファイルを適用した関数の数が表示されます。計測し直すときは「リビルド」を選びます。通常版の `bin/Egaroucid_for_Console.exe` はそのまま残ります。

Developer PowerShell でも同じ構成を指定できます。

```powershell
msbuild Egaroucid_for_Console.sln /t:Rebuild /p:Platform=x64 /p:Configuration=SIMD_PGO
```

## 計測に使う CPU

SIMD 版の計測には AVX2、AVX512 版には AVX-512 対応の CPU が必要です。AMD 版は同じ命令セットを使える Intel CPU でも計測できます。AMD 版では反転処理と評価関数の実装が変わるため、同じ局面を使って構成ごとにプロファイルを作ります。

AVX-512 非対応の PC では、[Intel SDE の Windows 版](https://www.intel.com/content/www/us/en/download/684897/intel-software-development-emulator.html) を展開し、フォルダー一式を `build_Egaroucid_for_Console/IntelSDE/sde.exe` がある配置にします。このファイルがあると、AVX512 の 2 構成だけが計測時に `sde.exe -skx --` を使います。別の場所に展開した場合は、Visual Studio の起動前に環境変数 `PgoSde` に `sde.exe` の絶対パスを設定するか、MSBuild に `/p:PgoSde=...` を渡してください。

完成した AVX512 版を直接実行するには AVX-512 が必要です。SDE 上の実行時間や NPS は実機の性能比較には使えません。

## 計測内容と確認方法

[positions.txt](positions.txt) の前半 8 局面は中盤、後半 8 局面は 13～18 マス空きの終盤です。`bin/problem` の `cold_endgame_2026-08-23_egrcd.txt`、`yomikiri_ggs.txt`、`accuracy_test/accuracy_test.jsonl` から選んでいます。レベル 15、1 スレッド、定石なし、ハッシュレベル 18、乱数シード 1 で探索します。

[Console 版の設定](ConsolePGO.targets) を使い、[共通のビルド処理](../msvc_pgo/SearchPGO.targets) が同じ `/GL` オブジェクトを最初に `/LTCG /GENPROFILE`、計測後に `/LTCG /USEPROFILE` でリンクします。評価ファイルの読み込みなどの初期化は [PgoAutoSweep](https://learn.microsoft.com/en-us/cpp/build/pgoautosweep?view=msvc-170) で探索と分け、探索のカウンターだけを取り込みます。

プロファイルとログは `build_Egaroucid_for_Console/x64/<構成名>/` に保存します。ハッシュレベル 18 のファイルがない場合、`training.log` に `can't open hash18.eghs` と記録され、エンジンが指定シードでハッシュを生成します。計測した関数と実行回数は次のコマンドで確認できます。

```powershell
pgomgr /summary build_Egaroucid_for_Console\x64\SIMD_PGO\console.pgd
```
