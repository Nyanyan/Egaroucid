# オセロAI Egaroucid

<div style="text-align:center">世界最強レベルAI搭載 オセロ研究支援アプリ</div>





Egaroucidは世界最強クラスのオセロAIを搭載した無料のオセロ研究・対戦用アプリです。発音は [ɪɡɑɻˈəʊsid] (えがろーしっ＼ど　えがろ＼うしっど) を想定しています。


REPLACE_DOWNLOAD_BUTTON_HERE


## ラインナップ

全てフリーソフトとして公開しています。EgaroucidとEgaroucid for Consoleは同一の強い思考エンジンですが、Egaroucid for Webは簡易的な思考エンジンを搭載しています。

<div class="table_wrapper"><table>
    <tr>
        <th>名称</th>
        <th>動作環境</th>
    </tr>
    <tr>
        <td>[Egaroucid](./download/)</td>
        <td>Windows8以上</td>
    </tr>
    <tr>
        <td>[Egaroucid for Console](./console/)</td>
        <td>Windows MacOS Linux</td>
    </tr>
    <tr>
        <td>[Egaroucid for Web](./web/)</td>
        <td>任意のWebブラウザ</td>
    </tr>
    <tr>
        <td>[Egaroucid Engine Library](./library/)</td>
        <td>Windows MacOS Linux</td>
    </tr>
    </table></div>



<div class="centering_box">
	<img class="pic" src="img/egaroucid_family_ja.png" alt="Egaroucid Family">
</div>


## 対戦実績

- [オセロAI大会 3位](https://hcyrano.github.io/GGS-Tournaments/#/t/december) @[Generic Game Server](https://skatgame.net/mburo/ggs/) (2026/12/20)
- [オセロAI大会 3位](https://hcyrano.github.io/GGS-Tournaments/#/t/june) @[Generic Game Server](https://skatgame.net/mburo/ggs/) (2026/06/27)
- オセロAI大会 準優勝 @[Generic Game Server](https://skatgame.net/mburo/ggs/) (2025/11/01)
- オセロAI大会 優勝 @[Generic Game Server](https://skatgame.net/mburo/ggs/) (2024/12/08)
- [CodinGame Othello](https://www.codingame.com/multiplayer/bot-programming/othello-1) 世界1位 (2021/11/22、2023/09/08、2025/02/01)


## 特徴

- 正確で高速な独自の評価関数
- 高速な探索
- AIとの対局
  - 独自GUIでの対局
  - Go Text Protocol (GTP)対応GUIを用いた対局(Egaroucid for Console)
    - GoGui
    - Quarry
- 対局解析
- 評価値・うみがめ数の表示
- 各種入出力
- bookを自動/手動で作成/修正
- Egaroucid/Edax形式bookの追加・統合
- 定石名の表示
- [Siv3D](https://siv3d.github.io/)による綺麗なGUI


## 導入する

### Egaroucid

[ダウンロードページ](./download/)より自分の環境に合ったものをダウンロードし、インストーラを実行してください。

### Egaroucid for Console

[コンソール版導入ページ](./console/)の解説に従ってダウンロードまたはビルドをしてください。

### Egaroucid for Web

ダウンロードやインストールの必要はありません。[Web版ページ](./web/)で今すぐ遊べます。



## 公式ドキュメント

Egaroucid公式として公開している色々な資料です。日本語のみで書いてあります。

- [使い方](./usage/): ソフトの使い方を機能一つ一つ解説しています
- [Book詳説](./usage/book/): Bookの使い方を詳しく解説しています
- [技術解説](./technology/explanation/): オセロAI制作の役に立ちそうな専門的な話を解説しています


## 紹介記事

Egaroucidを紹介していただいた記事です

- [世界最強の「オセロAI」を作った大学生　創作の原点は「1冊の絵本」](https://web.quizknock.com/othello-ai): QuizKnock Webメディアで丁寧に紹介していただきました
- [Egaroucid: An Othello app review](https://www.worldothello.org/news/354/egaroucid-an-othello-app-review): 世界オセロ連盟のニュースで紹介していただきました



## その他のドキュメント

Egaroucidに関連するその他の資料です。読み物が多めです。

- [オセロAI世界1位になってオセロAIをｶﾝｾﾞﾝﾆﾘｶｲｼﾀ話](https://qiita.com/Nyanyan_Cube/items/195bdc47bb1d7c6f8b24): オセロAI制作の初期にコンテストで1位になった話です
- [オセロAI世界大会で優勝した話](https://qiita.com/Nyanyan_Cube/items/e104595c48e6ac67475b): コンテスト側による制約の少ないオセロAI大会で優勝した話です。ｶﾝｾﾞﾝﾆﾘｶｲｼﾀ話で「真の世界最強」と書いたオセロAIに、3年かけてほぼたどり着きました
- [みんな、とにかくオセロAIを作るんだ](https://qiita.com/Nyanyan_Cube/items/1839732d7bdf74caff21): オセロAIを作ると何が良いのかを解説しています
- [オセロAIの教科書](https://note.com/nyanyan_cubetech/m/m54104c8d2f12): オセロAI制作を初歩から解説したマガジンです。全編無料です。サンプルコードもあります。ちょっと古い記事なので、近々更新したいです…
- [オセロAI世界1位が最弱オセロAIを作った話(読み物編)](https://note.com/nyanyan_cubetech/n/n2674dd6f5973): 負けオセロAI [Egaroucen](https://www.egaroucen.nyanyan.dev/)(自分調べで世界最弱)制作の物語です
- [オセロAI世界1位が最弱オセロAIを作った話(技術編)](https://qiita.com/Nyanyan_Cube/items/43d8627539c73459635c): 負けオセロAI [Egaroucen](https://www.egaroucen.nyanyan.dev/)(自分調べで世界最弱)の技術解説です
- [世界1位のオセロAIをSiv3Dで人生初アプリ化した話](https://qiita.com/Nyanyan_Cube/items/bfb2bc3ba7a93c83f2d1): オセロAIを実際に画面上で動くソフトウェアとして公開した話です


### Othello is Solvedに関する資料

2023年10月30日付で、[Othello is Solved](https://doi.org/10.48550/arXiv.2310.19387)という論文がarXivに投稿されました。私はこの論文の著者ではありませんが、専門ど真ん中なこともあり、この論文を読んで勝手に解説を書きました。Egaroucidに直接関係するものではありませんが、論文の読解にはEgaroucid開発の経験が役立ちましたのでここで紹介します。おそらく日本語でアクセスできる解説の中では一番正確かつ詳しいと思います。

- [Othello is Solved (Hiroki Takizawa)](https://doi.org/10.48550/arXiv.2310.19387): 原文(英語)です。
- [「オセロが解けた」を白黒ハッキリさせようじゃないか](https://note.com/ipsj/n/n86f6dbfbfc7a): 情報処理学会の学会誌に特別解説として執筆した記事です。論文解説として短くまとめました。
- [Othello is Solved 論文解説 (私見)](https://qiita.com/Nyanyan_Cube/items/a373da3157cdd117afcc): 1万7千字という長大な文章ですが、論文について詳しく解説しています。




## バグ報告・新機能の提案などを募集しています

[こちらのGoogleフォーム](https://docs.google.com/forms/d/e/1FAIpQLSd6ML1T1fc707luPEefBXuImMnlM9cQP8j-YHKiSyFoS-8rmQ/viewform)より意見を受け付けています。

- 不具合を発見した
- Egaroucidの翻訳をしたい
- こんな機能が欲しい
- こうしたらもっと良くなりそう
- ユーザテストに参加したい

など、様々な意見をお待ちしております。



## OSSへの貢献を歓迎します

EgaroucidはGPL-3.0ライセンスの下で作られたオープンソースソフトウェアです。[GitHub](https://github.com/Nyanyan/Egaroucid)にて全てのコードを公開しています。プルリクエストなどによる貢献を歓迎しています。



## Egaroucidを使用したアプリを作る場合

GPL-3.0ライセンスの下で自由に使っていただいて構いません。GPLの感染が気になる場合にはご相談ください。



利用した場合には(義務ではありませんが)利用報告をいただけると喜びます。



## 引用

論文などでEgaroucidを利用することを歓迎します。

引用する際は、以下のような形式を参考に、論文の引用フォーマットに合わせていただけると幸いです。

日本語の場合: ```山名琢翔: Egaroucid, https://www.egaroucid.nyanyan.dev/```

英語の場合: ```Yamana, Takuto.: Egaroucid, https://www.egaroucid.nyanyan.dev/```



## 謝辞

開発に多大なる貢献をしていただいた方々に感謝します(順不同、敬称略)。

- UIデザイン
  - 金子映像
- 技術提供・[GitHubコントリビュータ](https://github.com/Nyanyan/Egaroucid/graphs/contributors)
  - 奥原俊彦
  - 笹倉颯人
  - RuiRui
  - acepck
  - 石井颯太郎
  - Benson Muite
  - Folkert van Heusden
  - HiraokaTakuya
  - Nolan Chu
  - Ben Stokmans
  - seigot
  - わんりゅー
  - ケシイ
- 翻訳
  - ZhangHengge (簡体字)
  - YuYutw123 (繁体字(台湾))
- 技術的アドバイス
  - Jon Marc Hornstein
- 定石名整理・提供
  - Kyrin (日本語)
  - わんりゅー (日本語)
  - うえのん (日本語)
  - Matthias Berg (英語)
  - 台湾オセロコミュニティ (繁体字中国語 翻訳・校閲)
  - 黑白棋王者 (OTHELLO KING) 開発者 James Chiu (繁体字中国語 整理・補訳)
- Book提供
  - Gunnar Andersson
- ユーザテスト
  - Ben Seeley
  - わんりゅー
  - 大賀菜央
  - 倉橋哲史
  - 出本大起
  - まてぃか
  - Nettle蕁麻
  - okojoMK
  - 高田征吾
  - まだらぬこ
  - 長野泰志
  - trineutron
  - クルトン




## Egaroucid関連リンク

- [Egaroucid GitHub レポジトリ](https://github.com/Nyanyan/Egaroucid)
- [自作最弱オセロAI](https://www.egaroucen.nyanyan.dev/)
- [作者Webサイト](https://nyanyan.dev/ja/)
- [作者Twitter](https://twitter.com/takuto_yamana)


## 第三者による関連リンク

以下は第三者によるEgaroucid関連リンクの紹介です。Egaroucidの作者はこれらのリンクに対して責任を負いません。

- [Egaroucid形式のbook配布](https://hasera.net/othello/Egaroucid-book.html): Egaroucidでそのまま使える高精度なbookを公開してくださっています。



## Egaroucid関連資料を使用した第三者の作品

EgaroucidやEgaroucidの学習データ等を使用した、第三者によって開発された作品です。

- [Deft Reversi](https://github.com/ikepggthb/deft-reversi): Rust製のリバーシAIです。一部の実装でEgaroucidの実装を参考にしていただきました。評価関数の学習にはEgaroucidの[学習データ](./technology/train-data/)が使われています。
- [黑白棋王者（OTHELLO KING）](https://apps.apple.com/jp/app/id6804113010): 台湾で開発されたiPhone向けのオセロアプリです。AIとの対戦や対局の分析ができます。序盤の局面を評価する際に、Egaroucidに付属する[標準book](./usage/book/)のスコアが使われています。また、Egaroucidの繁体字の定石名は黑白棋王者開発者が提供してくださいました。
- リバーシ Ultimate [Google Play](https://play.google.com/store/apps/details?id=com.tools1224.reversi) [App Store](https://apps.apple.com/jp/app/id6837666962): AIや人間を相手にリバーシの対戦ができるスマホアプリです。アプリの独自AIの開発に、Egaroucidの[学習データ](./technology/train-data/)を使用していただけたようです。
- [edax-fm-reversi](https://github.com/Yoka0014/edax-fm-reversi): Edaxの評価関数にFactorization Machineを取り入れたもので、非常に強いです。評価関数の学習にEgaroucidの[学習データ](./technology/train-data/)が使用されています。関連論文も発表されています：
  - 岡下, 雄市朗，首藤, 裕一：リバーシにおけるFactorization Machineを用いた新たな評価関数の提案，研究報告ゲーム情報学（GI），Vol.2026-GI-57，pp.1-8（2026）．[https://ipsj.ixsq.nii.ac.jp/records/2007474](https://ipsj.ixsq.nii.ac.jp/records/2007474)
- [リバーシ盤](https://reversi.shiroshiba-lab.jp/): リバーシAIを搭載したWebアプリです。「高性能AI」として[Egaroucid for Web](./web/)が使用されています。
- [iSReversi](https://github.com/bkmgit/isreversi): Benson Muiteさんによる、Egaroucidを活用したリバーシアプリの開発プロジェクトです。クロスプラットフォーム開発フレームワーク「LambdaNative」を使用して開発が進められています。
- [スマッチ リバーシ・チェス・将棋・囲碁](https://smatch-jp.com/games/): 様々なゲームでAIと対戦できるWebアプリです。リバーシの「さいきょう」として[Egaroucid for Web](./web/)が使用されています。
- [PAPP Tournament Suite](https://github.com/venylol/papp): オセロの大会における対戦組み合わせ作成ソフトウェアです。Egaroucid for Consoleが対局の解析エンジンとして活用されています。このソフトの作者である[RuiRui](https://github.com/venylol)さんはEgaroucidにも多数Pull RequestやIssueで貢献してくださっています。
- [リバーシWeb](https://reversi.yuki-lab.com/): Webサイトで遊べるオセロAIです。勝ち進むと対戦できる最上級AIとして、[Egaroucid for Web](./web/)の思考エンジンが使われています。
- [Reversi Nexus](https://reversi.nexus/): Webサイトやデスクトップ、モバイルで遊べるオセロAIです。Egaroucidの[学習データ](./technology/train-data/)や[技術資料](./technology/explanation/)を参考にしていただいたようです。





## 他のオセロAI

近年のオセロAIを紹介します。

- [Edax 4.6](https://github.com/abulmo/edax-reversi):  強豪かつ有名なオセロAIです。EgaroucidはEdaxのアイデアを多く参考にしています。
- [Edax 4.5](https://github.com/okuhara/edax-reversi-AVX): Edax 4.4をAVXに最適化したものです。とても速く、Egaroucidでも一部の工夫を参考にしています。
- [Master Reversi](http://t-ishii.la.coocan.jp/hp/mr/): 強豪かつ高速なオセロAIです。
- [FOREST](https://lapagedolivier.fr/forest.htm): 深層学習を利用した評価関数でαβ法を行うオセロAIです。評価関数の精度が非常に良いです。
- [dekunobou](https://dekunobou.jj1guj.net/): 遺伝的アルゴリズムで評価関数を調整したユニークなオセロAIです。dekunobouの開発者は将棋AIの開発でも有名です。
- [WZebra](http://www.radagast.se/othello/download.html): 2005年頃まで開発されていたオセロAIです。Egaroucidの旧バージョンでは、作者の許可の下でWZebraのbookを元に値を修正して標準付属bookを作っていました。すでに開発は止まっていますが敬意を表して紹介します。
- [Logistello](https://skatgame.net/mburo/log.html): 1997年に当時の世界チャンピオン村上健氏に勝利したオセロAIです。Logistelloで考案された技術はEgaroucidでも基礎的なところで使用しています。すでに開発は止まっていますが敬意を表して紹介します。



## 作者

[山名琢翔](https://nyanyan.dev/ja/)





