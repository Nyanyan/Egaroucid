# Egaroucid Source Code

Egaroucidのソースコードです



## ラインナップ

* Egaroucid
  * GUIを搭載したオセロAIソフト
  * メインのアプリ
* Egaroucid for Console
  * コンソールアプリ
  * Egaroucidと同じ思考エンジン
* Egaroucid for Web
  * Web版
  * Wasmとして使用する
  * 簡易的な思考エンジン
* Egaroucid Light
  * コンソールアプリ
  * Web版と同じ思考エンジン
  * 動作確認用

詳細は[公式サイト](https://www.egaroucid.nyanyan.dev/ja/)をご覧ください。



## ビルド方法

### Egaroucid

Windows、MaxOS、Linuxでビルドできます。

#### Windows

* 必要なものを準備する

  * [VisualStudio](https://visualstudio.microsoft.com/ja/)

  * [Siv3Dライブラリ](https://siv3d.github.io/ja-jp/)

* ```Main.cpp```をビルドする

  * 以下のフォルダ内のコードをインクルードしている
    * ```engine```
    * ```gui```
  * C++17以上でビルドする必要がある

#### MacOS

GitHubコントリビューターによってMac版のコンパイルが可能になりました。詳細な手順はそのうち追記します。

#### Linux

GitHubコントリビューターによってLinux版のコンパイルが可能になりました。

cmakeコマンドで、```-DBUILD_GUI=ON```オプションをつけてビルドことができます。ArchLinux環境にて、g++ 15.2.1,  clang 17.0.6で動作を確認済みとのことです。

- ユーザが自分でOpenSiv3Dをビルドしてインストールする。方法は[Siv3D公式サイト](https://siv3d.github.io/ja-jp/download/ubuntu/)の記述を参照のこと
- Egaroucidをgit cloneする
- ```cmake -S . -B build -DBUILD_GUI=ON```
- ```cmake --build build```

### Egaroucid for Console

様々なプラットフォームでビルドできます

* 必要なものを準備する
  * ```g++```か```cmake```
* ```Egaroucid_console.cpp```をビルドする
  * 詳細: https://www.egaroucid.nyanyan.dev/ja/console/
  * 以下のフォルダ内のコードをインクルードしている
    * ```engine```
    * ```console```

#### NNUE と探索の既定設定

`src/engine` を使うGUI、Console、エンジンライブラリでは、通常版もGGS版も16パターンのNNUEを使います。
`eval.egev2` と同じディレクトリに、幅128の残差モデル `nnue.egnn` と枝刈り用の補助モデル `nnue_mpc.egnh` が必要です。
配布スクリプトは `bin/resources` からこれらをまとめてコピーします。Web版とそのエンジンを使うLightは対象外です。

中盤の探索末端ではパターン評価にNNUEの補正を加えます。ヌルウィンドウ探索やMPCでは、パターン評価が判定の境界から6石を超えて離れている場合に補正を省く処理があります。
Consoleの `-v` では `EGAROUCID_NNUE=1`、`-noise` では読み込んだ重みと幅を確認できます。パターン評価だけで比較する場合はコンパイラに `-DEGAROUCID_NNUE=0` を渡します。

| 構成 | 実行する処理 |
| --- | --- |
| 全ネイティブ版 | NNUEとMPCの補助モデル、MPC誤差の表引き、置換表の単一走査、PVの手順選択（P51）、終盤の探索結果の再利用 |
| x86-64 SIMD版 | パターンのインデックスをNNUEと共有し、幅128の重みをまとめて加算。CPUが対応する場合にVPDPBUSDを使用 |
| Generic・ARM・32ビットx86版 | 盤面からインデックスを求め、同じ重みでスカラー計算 |
| WindowsのGGS版のみ | Large Pageで置換表と評価テーブルを確保。権限や空きメモリが不足すると起動を中止 |

GGS大会用のConsoleはCMakeで `-DIS_GGS_1MIN=ON` または `-DIS_GGS_3MIN=ON` の一方を指定します。
3分用の時間配分、先読みのスケジュール、終盤の読み切り制限は3分版だけに適用されます。
Windowsでは `INCLUDE_GGS` または `IS_GGS_TOURNAMENT` が有効な版で「メモリ内のページのロック」権限が必要です。
権限のない環境でGGS版を検証する場合は、コンパイル時に `-DEGAROUCID_LARGE_PAGES=0` を渡せます。通常版ではLarge Pageを使いません。

#### 追加の大型モデルを使う場合

x86-64 SIMD版で `-DEGAROUCID_NNUE_MAX_WIDTH=512` を指定すると、大型モデルも読み込みます。
従来の実験用にコンパイラへ `-DEGAROUCID_NNUE` を明示した場合も、最大幅の既定値は512です。
主変化探索（PV）の葉では、パターン評価値と探索窓の下限 `alpha` の差が1石以内のときに幅512・隠れ層の幅32の評価ファイル `nnue_large.egnn` を使います。
差が1石より大きいPVの葉では共有のNNUEを使います。ヌルウィンドウ探索（NWS）では従来どおりの評価を使います。

`nnue_large.egnn` はパターン評価ファイルと同じフォルダ（既定では実行ファイルの隣の `resources/`）に置きます。
環境変数 `EGAROUCID_NNUE_LARGE_FILE` で別のファイルを指定できます。
大型評価ファイルを使わない場合は `-DEGAROUCID_NNUE_NO_LARGE` を指定してビルドします。この場合、最大幅の既定値は256です。

次のフラグを一つでも指定すると、PVの1石以内という既定の条件は追加されません。

| フラグ | 大型評価ファイルを使う葉 |
| --- | --- |
| `EGAROUCID_NNUE_LEAF_LARGE=N` | PVとNWSの両方で、パターン評価値と `alpha` の差がN石以内 |
| `EGAROUCID_NNUE_LARGE_PV` | 対象となるPVの葉すべて |
| `EGAROUCID_NNUE_LARGE_PV_NEAR=N` | PVで、パターン評価値と `alpha` の差がN石以内 |
| `EGAROUCID_NNUE_LARGE_NWS=N` | NWSで、パターン評価値と `alpha` の差がN石以内 |

`EGAROUCID_NNUE_LARGE_PV` と `EGAROUCID_NNUE_LARGE_PV_NEAR` の一方を選び、`EGAROUCID_NNUE_LARGE_NWS` と組み合わせられます。`EGAROUCID_NNUE_LEAF_LARGE` と `EGAROUCID_NNUE_NO_LARGE` は、いずれも他の大型評価フラグと併用できません。
`EGAROUCID_NNUE_MAX_WIDTH` を指定した場合は、その幅が優先されます。最大幅を明示的に256にし、大型評価のフラグを省略すると、共有のNNUEを使います。
12パターン構成の `EGAROUCID_NNUE_PATTERNS12` では、共有の評価行を使う16パターン構成向けの既定値は適用されません。

### Egaroucid for Web

Wasmとして使います。

* 必要なものを準備する

  * ```em++```
    * バージョン3.1.20で動作確認済み

* ```Egaroucid_for_Web.cpp```をビルドする

  * コマンドは以下

  * ```
    em++ Egaroucid_for_Web.cpp -s WASM=1 -o ai.js -s "EXPORTED_FUNCTIONS=['_init_ai', '_ai_js', '_calc_value', '_stop', '_resume', '_malloc', '_free']" -O3 -s TOTAL_MEMORY=67108864 -s ALLOW_MEMORY_GROWTH=1
    ```

  * 初期メモリは64MiBで、不足した場合は自動的に拡張する

  * 以下のフォルダ内のコードをインクルードしている
    * ```web```
  
  * ```ai.js```と```ai.wasm```をJavaScriptなどから呼び出して使う
  * Webページでは`engine.js`が`worker.js`を起動し、AIの初期化・着手・ヒント計算を画面とは別のスレッドで実行する
  * Workerの回帰テストはリポジトリ直下で`node --test web_resources/test_web_worker.cjs`を実行する

### Egaroucid Light

Egaroucid for Webの思考エンジンをそのまま流用したもの

* 必要なものを準備する
  * ```g++```
* ```Egaroucid_light.cpp```をビルドする

開発者自身動作確認用途でしか使っていないので、特にサポートはありません。



## 各フォルダの説明

* ```console```
  * Egaroucid for ConsoleのUI関連
* ```engine```
  * EgaroucidおよびEgaroucid for Consoleの思考エンジン
* ```gui```
  * EgaroucidのGUI関連
* ```tools```
  * Egaroucid制作時に使用したツール
  * 評価関数の学習に使うコードなどはここに入っている
* ```web```
  * Egaroucid for WebおよびEgaroucid Lightのコード



## 参考資料

### Egaroucid

[公式サイト](https://www.egaroucid.nyanyan.dev/ja/)をご覧ください。

[使い方](https://www.egaroucid.nyanyan.dev/ja/usage/)も公開しています。

### Egaroucid for Console

[公式サイトの専用ページ](https://www.egaroucid.nyanyan.dev/ja/console/)をご覧ください。

以下のコマンドで使用できるオプションやコマンドを確認できます。

```
$ Egaroucid_for_console.exe -help
```

### Egaroucid for Web

[遊べるページ](https://www.egaroucid.nyanyan.dev/ja/web/)で公開しています。

公開APIとして用意した各関数の説明は以下の通りです。

* ```int _init_ai()```
  * initialize Egaroucid for Web.
  * always returns 0

* ```int _ai_js(int arr_board[64], int level, int ai_player)```
  * calculate the best move. 
  * ```arr_board```: array representing a board
    * ```0``` for black disc
    * ```1``` for white disc
    * ```-1``` for empty square
  * ```level```: Egaroucid's level
    * ```0``` to ```15```
  * ```ai_player```: Who will put a disc?
    * ```0``` for black
    * ```1``` for white
  * returns ```coord * 1000 + value```
    * ```coord```: ```0``` for h8, ```1``` for g8, ..., ```63``` for a1
    * ```value```: ```-64``` to ```64```, estimated Egaroucid's score
* ```void _calc_value(int arr_board[64], int res[74], int level, int ai_player)```
  * calculate score of each legal moves
  * ```arr_board```: array representing a board
    * ```0``` for black disc
    * ```1``` for white disc
    * ```-1``` for empty square
  * ```res```: array to store result
    * ```res[10 + coord] == value for the coord```
  * ```level```: Egaroucid's level
    * ```0``` to ```15```
  * ```ai_player```: Who will put a disc?
    * ```0``` for black
    * ```1``` for white
* ```void _stop()```
  * stop all calculation
* ```void _resume()```
  * restart all calculation



## Egaroucid Engine Library (Experimental)

### Build (CMake)

```bash
cmake -S . -B build_lib -DBUILD_ENGINE_LIB=ON -DBUILD_CONSOLE=OFF -DBUILD_GUI=OFF
cmake --build build_lib --config Release
```

Add `-DNO_BOOK=ON` to the CMake configuration command to exclude opening book
support from the library, console and GUI. This skips loading `book.egbk3`
during initialization. The C API keeps the same layout and ignores `use_book`
and `book_accuracy_level`. Book support is enabled by default.

For direct compiler builds, define `NO_BOOK`. For the supplied Visual Studio
projects, use `/p:NoBook=true` with MSBuild to also skip the GUI's post-build
book copy.

### Public Header

```c
#include <egaroucid/egaroucid.h>
```

### Board Convention

- `board[64]`: `0=a1`, `1=b1`, ..., `63=h8`
- cell value: `-1` empty, `0` black, `1` white
- player: `0` black to move, `1` white to move

### Minimal Usage (C)

```c
#include <stdio.h>
#include <string.h>
#include <egaroucid/egaroucid.h>

int main(void) {
    if (egaroucid_global_init("bin/resources") != EGAROUCID_OK) {
        return 1;
    }

    egaroucid_engine* engine = egaroucid_create();
    if (!engine) {
        return 1;
    }

    int board[64];
    for (int i = 0; i < 64; ++i) {
        board[i] = EGAROUCID_EMPTY;
    }
    board[27] = EGAROUCID_WHITE; /* d4 */
    board[28] = EGAROUCID_BLACK; /* e4 */
    board[35] = EGAROUCID_BLACK; /* d5 */
    board[36] = EGAROUCID_WHITE; /* e5 */

    egaroucid_search_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.size = sizeof(opt);
    opt.level = 21;
    opt.use_book = 1;
    opt.use_multi_thread = 1;
    opt.time_limit_ms = -1; /* currently ignored */

    egaroucid_search_result res;
    memset(&res, 0, sizeof(res));
    res.size = sizeof(res);

    if (egaroucid_search_array(engine, board, EGAROUCID_BLACK, &opt, &res) == EGAROUCID_OK) {
        printf("best move=%d value=%d\n", res.move, res.value);
    }

    int legal_moves[64];
    int n_legal = 0;
    if (egaroucid_get_legal_moves(board, EGAROUCID_BLACK, legal_moves, &n_legal, NULL) == EGAROUCID_OK) {
        printf("n_legal=%d\n", n_legal);
    }

    if (res.move >= 0) {
        int flipped[64];
        int n_flipped = 0;
        if (egaroucid_get_flipped_discs(board, EGAROUCID_BLACK, res.move, flipped, &n_flipped, NULL) == EGAROUCID_OK) {
            printf("n_flipped=%d\n", n_flipped);
        }
    }

    egaroucid_destroy(engine);
    return 0;
}
```

