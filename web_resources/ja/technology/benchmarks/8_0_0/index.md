# Egaroucid 8.0.0 ベンチマーク

## The FFO endgame test suite

[The FFO endgame test suite](http://radagast.se/othello/ffotest.html)はオセロAIの終盤探索力の指標として広く使われるベンチマークです。各テストケースを完全読みし、最善手を計算します。探索時間と訪問ノード数を指標に性能を評価します。NPSはNodes Per Secondの略で、1秒あたりの訪問ノード数を表します。ここでは、The FFO endgame test suiteのうち40番から59番を実行した結果を掲載します。

比較対象として、[Edax 4.7](https://github.com/abulmo/edax-reversi/releases/tag/v4.7)、[Edax AVX 4.5.6.1](https://github.com/okuhara/edax-reversi-AVX/releases/tag/v4.5.6.1)、[Heath 4.5.5-heath.25](https://github.com/Nikque/Heath/releases/tag/v4.5.5-heath.25)、[Neural Reversi 6.4.0](https://github.com/natsutteatsuiyone/neural-reversi/releases/tag/v6.4.0)、[Deft Reversi model-v6](https://github.com/ikepggthb/deft-reversi/releases/tag/model-v6)、[Edax FM v4.6](https://github.com/Yoka0014/edax-fm-reversi/releases/tag/v4.6)、[Melody Dev-2026-12-21](https://github.com/HCyrano/Melody/releases/tag/Dev-2026-12-21)の結果も掲載します。各条件で3回測定し、探索時間の中央値となった回の結果を掲載しています。なお、エンジンによって時間計測方法、ノードの数え方、ハッシュの指定単位は異なります。

### Core i9-13900K (32スレッド)

Core i9-13900KではAVX512版が動かないため、AVX2対応版およびGeneric版を32スレッドで実行した結果を掲載します。

<div class="table_wrapper">
<table>
<tr>
<th>AI</th><th>版</th><th>時間(秒)</th><th>ノード数</th><th>NPS</th><th>ファイル</th>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Clang native (AVX2)</td><td>15.408</td><td>14696645187</td><td>953832112</td><td><a href="./files/000_ffo40_59_Core_i9-13900K_Egaroucid_Clang_AVX2_32t.txt">000_ffo40_59_Core_i9-13900K_Egaroucid_Clang_AVX2_32t.txt</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>SIMD (AVX2)</td><td>17.174</td><td>14919358743</td><td>868717756</td><td><a href="./files/001_ffo40_59_Core_i9-13900K_Egaroucid_SIMD_32t.txt">001_ffo40_59_Core_i9-13900K_Egaroucid_SIMD_32t.txt</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Generic</td><td>25.730</td><td>15106231117</td><td>587105756</td><td><a href="./files/002_ffo40_59_Core_i9-13900K_Egaroucid_Generic_32t.txt">002_ffo40_59_Core_i9-13900K_Egaroucid_Generic_32t.txt</a></td>
</tr>
<tr>
<td>Neural Reversi 6.4.0</td><td>v3 (AVX2)</td><td>8.422</td><td>12145670032</td><td>1442091214</td><td><a href="./files/010_ffo40_59_Core_i9-13900K_Neural-Reversi-6.4.0_v3_32t.txt">010_ffo40_59_Core_i9-13900K_Neural-Reversi-6.4.0_v3_32t.txt</a></td>
</tr>
<tr>
<td>Deft Reversi model-v6</td><td>Raptor Lake (AVX2)</td><td>11.669</td><td>10304810448</td><td>883098872</td><td><a href="./files/011_ffo40_59_Core_i9-13900K_Deft_AVX2_32t.txt">011_ffo40_59_Core_i9-13900K_Deft_AVX2_32t.txt</a></td>
</tr>
<tr>
<td>Edax AVX 4.5.6.1</td><td>v3 (AVX2)</td><td>23.861</td><td>27593173730</td><td>1156413131</td><td><a href="./files/012_ffo40_59_Core_i9-13900K_Edax-AVX-4.5.6.1_v3_32t.txt">012_ffo40_59_Core_i9-13900K_Edax-AVX-4.5.6.1_v3_32t.txt</a></td>
</tr>
<tr>
<td>Heath 4.5.5-heath.25</td><td>v3 (AVX2)</td><td>24.015</td><td>24412895384</td><td>1016568619</td><td><a href="./files/013_ffo40_59_Core_i9-13900K_Heath-25_v3_32t.txt">013_ffo40_59_Core_i9-13900K_Heath-25_v3_32t.txt</a></td>
</tr>
<tr>
<td>Edax 4.7</td><td>v3 (AVX2)</td><td>24.438</td><td>28042304762</td><td>1147487714</td><td><a href="./files/014_ffo40_59_Core_i9-13900K_Edax-4.7_v3_32t.txt">014_ffo40_59_Core_i9-13900K_Edax-4.7_v3_32t.txt</a></td>
</tr>
<tr>
<td>Edax FM v4.6</td><td>v3 (AVX2)</td><td>44.703</td><td>38353637719</td><td>857965634</td><td><a href="./files/015_ffo40_59_Core_i9-13900K_Edax-FM_v3_32t.txt">015_ffo40_59_Core_i9-13900K_Edax-FM_v3_32t.txt</a></td>
</tr>
<tr>
<td>Melody Dev-2026-12-21</td><td>AVX2</td><td>49.080</td><td>32126510839</td><td>654494373</td><td><a href="./files/016_ffo40_59_Core_i9-13900K_Melody_AVX2_32t.txt">016_ffo40_59_Core_i9-13900K_Melody_AVX2_32t.txt</a></td>
</tr>
</table>
</div>


### Core i9-11900K (16スレッド)

Core i9-11900KではAVX512版が動きます。16スレッドで実行した結果を掲載します。

<div class="table_wrapper">
<table>
<tr>
<th>AI</th><th>版</th><th>時間(秒)</th><th>ノード数</th><th>NPS</th><th>ファイル</th>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Clang native (AVX512)</td><td>32.541</td><td>13772058566</td><td>423221737</td><td><a href="./files/100_ffo40_59_Core_i9-11900K_Egaroucid_Clang_AVX512_16t.txt">100_ffo40_59_Core_i9-11900K_Egaroucid_Clang_AVX512_16t.txt</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>AVX512</td><td>38.840</td><td>13748196034</td><td>353970031</td><td><a href="./files/101_ffo40_59_Core_i9-11900K_Egaroucid_AVX512_16t.txt">101_ffo40_59_Core_i9-11900K_Egaroucid_AVX512_16t.txt</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>SIMD (AVX2)</td><td>42.078</td><td>13781969735</td><td>327533859</td><td><a href="./files/102_ffo40_59_Core_i9-11900K_Egaroucid_SIMD_16t.txt">102_ffo40_59_Core_i9-11900K_Egaroucid_SIMD_16t.txt</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Generic</td><td>70.608</td><td>13934833927</td><td>197354887</td><td><a href="./files/103_ffo40_59_Core_i9-11900K_Egaroucid_Generic_16t.txt">103_ffo40_59_Core_i9-11900K_Egaroucid_Generic_16t.txt</a></td>
</tr>
<tr>
<td>Neural Reversi 6.4.0</td><td>v4 (AVX512)</td><td>19.011</td><td>11631397408</td><td>611800396</td><td><a href="./files/110_ffo40_59_Core_i9-11900K_Neural-Reversi-6.4.0_v4_16t.txt">110_ffo40_59_Core_i9-11900K_Neural-Reversi-6.4.0_v4_16t.txt</a></td>
</tr>
<tr>
<td>Deft Reversi model-v6</td><td>Rocket Lake (AVX512)</td><td>30.578</td><td>9630661796</td><td>314950975</td><td><a href="./files/111_ffo40_59_Core_i9-11900K_Deft_AVX512_16t.txt">111_ffo40_59_Core_i9-11900K_Deft_AVX512_16t.txt</a></td>
</tr>
<tr>
<td>Edax AVX 4.5.6.1</td><td>v4 (AVX512)</td><td>43.545</td><td>26196463684</td><td>601595216</td><td><a href="./files/112_ffo40_59_Core_i9-11900K_Edax-AVX-4.5.6.1_v4_16t.txt">112_ffo40_59_Core_i9-11900K_Edax-AVX-4.5.6.1_v4_16t.txt</a></td>
</tr>
<tr>
<td>Heath 4.5.5-heath.25</td><td>v4 (AVX512)</td><td>46.813</td><td>23750117345</td><td>507340212</td><td><a href="./files/113_ffo40_59_Core_i9-11900K_Heath-25_v4_16t.txt">113_ffo40_59_Core_i9-11900K_Heath-25_v4_16t.txt</a></td>
</tr>
<tr>
<td>Edax 4.7</td><td>v3 (AVX2)</td><td>49.843</td><td>26568103737</td><td>533035807</td><td><a href="./files/114_ffo40_59_Core_i9-11900K_Edax-4.7_v3_16t.txt">114_ffo40_59_Core_i9-11900K_Edax-4.7_v3_16t.txt</a></td>
</tr>
<tr>
<td>Edax FM v4.6</td><td>v4 (AVX512)</td><td>67.392</td><td>26927738407</td><td>399568768</td><td><a href="./files/115_ffo40_59_Core_i9-11900K_Edax-FM_v4_16t.txt">115_ffo40_59_Core_i9-11900K_Edax-FM_v4_16t.txt</a></td>
</tr>
<tr>
<td>Melody Dev-2026-12-21</td><td>AVX2</td><td>101.48</td><td>30620444284</td><td>301711951</td><td><a href="./files/116_ffo40_59_Core_i9-11900K_Melody_AVX2_16t.txt">116_ffo40_59_Core_i9-11900K_Melody_AVX2_16t.txt</a></td>
</tr>
</table>
</div>
