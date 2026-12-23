# Egaroucid 8.0.0 ベンチマーク

## The FFO endgame test suite

[The FFO endgame test suite](http://radagast.se/othello/ffotest.html)はオセロAIの終盤探索力の指標として広く使われるベンチマークです。各テストケースを完全読みし、最善手を計算します。探索時間と訪問ノード数を指標に性能を評価します。NPSはNodes Per Secondの略で、1秒あたりの訪問ノード数を表します。ここでは、The FFO endgame test suiteのうち40番から59番を実行した結果を掲載します。

比較対象として、[Edax 4.7](https://github.com/abulmo/edax-reversi/releases/tag/v4.7)、[Edax AVX 4.5.6.1](https://github.com/okuhara/edax-reversi-AVX/releases/tag/v4.5.6.1)、[Heath 4.5.5-heath.25](https://github.com/Nikque/Heath/releases/tag/v4.5.5-heath.25)、[Neural Reversi 6.4.0](https://github.com/natsutteatsuiyone/neural-reversi/releases/tag/v6.4.0)、[Deft Reversi model-v6](https://github.com/ikepggthb/deft-reversi/releases/tag/model-v6)、[Edax FM v4.6](https://github.com/Yoka0014/edax-fm-reversi/releases/tag/v4.6)、[Melody Dev-2026-12-21](https://github.com/HCyrano/Melody/releases/tag/Dev-2026-12-21)、[Kuroobi 0.1.0](https://github.com/htz/kuroobi/releases/tag/v0.1.0)の結果も掲載します。各条件で3回測定し、探索時間の中央値となった回の結果を掲載しています。

Kuroobiは公式ソースから計測用のコンソール版をビルドし、[評価データ v1.1](https://github.com/htz/kuroobi-weights/releases/tag/v1.1)を使用しました。

### Core i9-13900K (32スレッド)

Core i9-13900KではAVX512版が動かないため、AVX2対応版およびGeneric版を32スレッドで実行した結果を掲載します。

<div class="table_wrapper">
<table class="benchmark ffo-summary">
<tr>
<th>AI</th><th>版</th><th>時間(秒)</th><th>ノード数</th><th>NPS</th><th>ファイル</th>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Clang native (AVX2)</td><td>16.405</td><td>16985837544</td><td>1035406128</td><td><a href="./files/000_ffo40_59_Core_i9-13900K_Egaroucid_Clang_AVX2_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>SIMD (AVX2)</td><td>18.343</td><td>16259346051</td><td>886406043</td><td><a href="./files/001_ffo40_59_Core_i9-13900K_Egaroucid_SIMD_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Generic</td><td>31.515</td><td>16072415612</td><td>509992562</td><td><a href="./files/002_ffo40_59_Core_i9-13900K_Egaroucid_Generic_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Neural Reversi 6.4.0</td><td>v3 (AVX2)</td><td>8.422</td><td>12145670032</td><td>1442091214</td><td><a href="./files/010_ffo40_59_Core_i9-13900K_Neural-Reversi-6.4.0_v3_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Kuroobi 0.1.0</td><td>v3 (AVX2)</td><td>10.624</td><td>11332733061</td><td>1066711932</td><td><a href="./files/017_ffo40_59_Core_i9-13900K_Kuroobi-0.1.0_v3_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Deft Reversi model-v6</td><td>Raptor Lake (AVX2)</td><td>11.669</td><td>10304810448</td><td>883098872</td><td><a href="./files/011_ffo40_59_Core_i9-13900K_Deft_AVX2_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Edax AVX 4.5.6.1</td><td>v3 (AVX2)</td><td>23.861</td><td>27593173730</td><td>1156413131</td><td><a href="./files/012_ffo40_59_Core_i9-13900K_Edax-AVX-4.5.6.1_v3_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Heath 4.5.5-heath.25</td><td>v3 (AVX2)</td><td>24.015</td><td>24412895384</td><td>1016568619</td><td><a href="./files/013_ffo40_59_Core_i9-13900K_Heath-25_v3_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Edax 4.7</td><td>v3 (AVX2)</td><td>24.438</td><td>28042304762</td><td>1147487714</td><td><a href="./files/014_ffo40_59_Core_i9-13900K_Edax-4.7_v3_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Edax FM v4.6</td><td>v3 (AVX2)</td><td>44.703</td><td>38353637719</td><td>857965634</td><td><a href="./files/015_ffo40_59_Core_i9-13900K_Edax-FM_v3_32t.txt">ログ</a></td>
</tr>
<tr>
<td>Melody Dev-2026-12-21</td><td>AVX2</td><td>49.08&nbsp;</td><td>32126510839</td><td>654494373</td><td><a href="./files/016_ffo40_59_Core_i9-13900K_Melody_AVX2_32t.txt">ログ</a></td>
</tr>
</table>
</div>


### Core i9-11900K (16スレッド)

Core i9-11900KではAVX512版が動きます。16スレッドで実行した結果を掲載します。

なお、Egaroucid 7.8.0の測定時からこのCPUを搭載したPCのマザーボードを変更し、CPU自体のスピードが落ちたため、7.8.0の結果とは比較不可能です。

<div class="table_wrapper">
<table class="benchmark ffo-summary">
<tr>
<th>AI</th><th>版</th><th>時間(秒)</th><th>ノード数</th><th>NPS</th><th>ファイル</th>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Clang native (AVX512)</td><td>33.757</td><td>14825551788</td><td>439184518</td><td><a href="./files/100_ffo40_59_Core_i9-11900K_Egaroucid_Clang_AVX512_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>AVX512</td><td>38.979</td><td>14874788259</td><td>381610309</td><td><a href="./files/101_ffo40_59_Core_i9-11900K_Egaroucid_AVX512_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>SIMD (AVX2)</td><td>42.889</td><td>14688560476</td><td>342478502</td><td><a href="./files/102_ffo40_59_Core_i9-11900K_Egaroucid_SIMD_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Generic</td><td>82.629</td><td>14890979230</td><td>180214927</td><td><a href="./files/103_ffo40_59_Core_i9-11900K_Egaroucid_Generic_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Neural Reversi 6.4.0</td><td>v4 (AVX512)</td><td>19.011</td><td>11631397408</td><td>611800396</td><td><a href="./files/110_ffo40_59_Core_i9-11900K_Neural-Reversi-6.4.0_v4_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Kuroobi 0.1.0</td><td>v4 (AVX512)</td><td>23.906</td><td>10715978423</td><td>448259106</td><td><a href="./files/117_ffo40_59_Core_i9-11900K_Kuroobi-0.1.0_v4_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Deft Reversi model-v6</td><td>Rocket Lake (AVX512)</td><td>30.578</td><td>9630661796</td><td>314950975</td><td><a href="./files/111_ffo40_59_Core_i9-11900K_Deft_AVX512_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Edax AVX 4.5.6.1</td><td>v4 (AVX512)</td><td>43.545</td><td>26196463684</td><td>601595216</td><td><a href="./files/112_ffo40_59_Core_i9-11900K_Edax-AVX-4.5.6.1_v4_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Heath 4.5.5-heath.25</td><td>v4 (AVX512)</td><td>46.813</td><td>23750117345</td><td>507340212</td><td><a href="./files/113_ffo40_59_Core_i9-11900K_Heath-25_v4_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Edax 4.7</td><td>v3 (AVX2)</td><td>49.843</td><td>26568103737</td><td>533035807</td><td><a href="./files/114_ffo40_59_Core_i9-11900K_Edax-4.7_v3_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Edax FM v4.6</td><td>v4 (AVX512)</td><td>67.392</td><td>26927738407</td><td>399568768</td><td><a href="./files/115_ffo40_59_Core_i9-11900K_Edax-FM_v4_16t.txt">ログ</a></td>
</tr>
<tr>
<td>Melody Dev-2026-12-21</td><td>AVX2</td><td>101.48&nbsp;</td><td>30620444284</td><td>301711951</td><td><a href="./files/116_ffo40_59_Core_i9-11900K_Melody_AVX2_16t.txt">ログ</a></td>
</tr>
</table>
</div>

## 1手の制限時間を固定した対戦

Egaroucid 8.0.0は各AIと、1手1秒で250局、1手5秒で100局対戦しました。双方とも4スレッドを使用し、相手の手番中の先読みは無効にしました。

同じ開始局面から先手と後手を入れ替えて2局ずつ対戦し、勝敗は1局ごとに集計しました。勝率は引き分けを0.5勝として計算しています。

表はEgaroucidから見た成績です。レート差は勝率から推定したEloレーティングの差で、プラスならEgaroucidの勝ち越しです。平均石差は、各局の石差（Egaroucidの石数－相手の石数）を平均した値です。

### 1手1秒

<div class="table_wrapper">
<table class="benchmark fixed-time-results">
<thead>
<tr><th>対戦相手</th><th>局数</th><th>勝</th><th>分</th><th>敗</th><th>勝率</th><th>レート差</th><th>平均石差</th></tr>
</thead>
<tbody>
<tr><td>Heath 4.5.5-heath.25</td><td>250</td><td>77</td><td>77</td><td>96</td><td>0.4620</td><td>-26.5</td><td>-0.25</td></tr>
<tr><td>Neural Reversi 6.4.0</td><td>250</td><td>80</td><td>83</td><td>87</td><td>0.4860</td><td>-9.7</td><td>-0.06</td></tr>
<tr><td>Deft Reversi model-v6</td><td>250</td><td>95</td><td>80</td><td>75</td><td>0.5400</td><td>+27.9</td><td>+0.25</td></tr>
<tr><td>Edax FM v4.6</td><td>250</td><td>121</td><td>64</td><td>65</td><td>0.6120</td><td>+79.2</td><td>+0.74</td></tr>
<tr><td>Kuroobi 0.1.0</td><td>250</td><td>120</td><td>72</td><td>58</td><td>0.6240</td><td>+88.0</td><td>+0.78</td></tr>
<tr><td>Edax 4.7</td><td>250</td><td>129</td><td>71</td><td>50</td><td>0.6580</td><td>+113.7</td><td>+1.38</td></tr>
<tr><td>Edax AVX 4.5.6.1</td><td>250</td><td>144</td><td>62</td><td>44</td><td>0.7000</td><td>+147.2</td><td>+1.62</td></tr>
</tbody>
</table>
</div>

### 1手5秒

<div class="table_wrapper">
<table class="benchmark fixed-time-results">
<thead>
<tr><th>対戦相手</th><th>局数</th><th>勝</th><th>分</th><th>敗</th><th>勝率</th><th>レート差</th><th>平均石差</th></tr>
</thead>
<tbody>
<tr><td>Heath 4.5.5-heath.25</td><td>100</td><td>33</td><td>32</td><td>35</td><td>0.4900</td><td>-6.9</td><td>-0.04</td></tr>
<tr><td>Neural Reversi 6.4.0</td><td>100</td><td>34</td><td>31</td><td>35</td><td>0.4950</td><td>-3.5</td><td>-0.04</td></tr>
<tr><td>Deft Reversi model-v6</td><td>100</td><td>42</td><td>25</td><td>33</td><td>0.5450</td><td>+31.4</td><td>+0.34</td></tr>
<tr><td>Edax FM v4.6</td><td>100</td><td>40</td><td>27</td><td>33</td><td>0.5350</td><td>+24.4</td><td>+0.44</td></tr>
<tr><td>Kuroobi 0.1.0</td><td>100</td><td>40</td><td>31</td><td>29</td><td>0.5550</td><td>+38.4</td><td>+0.44</td></tr>
<tr><td>Edax 4.7</td><td>100</td><td>44</td><td>29</td><td>27</td><td>0.5850</td><td>+59.6</td><td>+0.76</td></tr>
<tr><td>Edax AVX 4.5.6.1</td><td>100</td><td>44</td><td>33</td><td>23</td><td>0.6050</td><td>+74.1</td><td>+0.88</td></tr>
</tbody>
</table>
</div>
