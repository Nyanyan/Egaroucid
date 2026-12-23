# Egaroucid 8.0.0 Benchmarks

## The FFO endgame test suite

[The FFO endgame test suite](http://radagast.se/othello/ffotest.html) is a widely used benchmark for endgame search performance in Othello AI. Each test case is completely solved to find the best move. Performance is evaluated using search time and the number of visited nodes. NPS stands for Nodes Per Second, representing the number of nodes visited per second. Here, we show the results of running test cases 40 through 59 from The FFO endgame test suite.

For comparison, results for [Edax 4.7](https://github.com/abulmo/edax-reversi/releases/tag/v4.7), [Edax AVX 4.5.6.1](https://github.com/okuhara/edax-reversi-AVX/releases/tag/v4.5.6.1), [Heath 4.5.5-heath.25](https://github.com/Nikque/Heath/releases/tag/v4.5.5-heath.25), [Neural Reversi 6.4.0](https://github.com/natsutteatsuiyone/neural-reversi/releases/tag/v6.4.0), [Deft Reversi model-v6](https://github.com/ikepggthb/deft-reversi/releases/tag/model-v6), [Edax FM v4.6](https://github.com/Yoka0014/edax-fm-reversi/releases/tag/v4.6), [Melody Dev-2026-12-21](https://github.com/HCyrano/Melody/releases/tag/Dev-2026-12-21), and [Kuroobi 0.1.0](https://github.com/htz/kuroobi/releases/tag/v0.1.0) are also shown. Each configuration was measured 3 times, and the result with the median search time is listed.

Kuroobi was built from the official source as a console binary for benchmarking, using [evaluation weights v1.1](https://github.com/htz/kuroobi-weights/releases/tag/v1.1).

### Core i9-13900K (32 threads)

The AVX512 edition does not run on Core i9-13900K, so the results shown are for the AVX2 and Generic editions run with 32 threads.

<div class="table_wrapper">
<table class="benchmark ffo-summary">
<tr>
<th>AI</th><th>Edition</th><th>Time (sec)</th><th>Nodes</th><th>NPS</th><th>File</th>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Clang native (AVX2)</td><td>16.405</td><td>16985837544</td><td>1035406128</td><td><a href="./files/000_ffo40_59_Core_i9-13900K_Egaroucid_Clang_AVX2_32t.txt">Log</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>SIMD (AVX2)</td><td>18.343</td><td>16259346051</td><td>886406043</td><td><a href="./files/001_ffo40_59_Core_i9-13900K_Egaroucid_SIMD_32t.txt">Log</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Generic</td><td>31.515</td><td>16072415612</td><td>509992562</td><td><a href="./files/002_ffo40_59_Core_i9-13900K_Egaroucid_Generic_32t.txt">Log</a></td>
</tr>
<tr>
<td>Neural Reversi 6.4.0</td><td>v3 (AVX2)</td><td>8.422</td><td>12145670032</td><td>1442091214</td><td><a href="./files/010_ffo40_59_Core_i9-13900K_Neural-Reversi-6.4.0_v3_32t.txt">Log</a></td>
</tr>
<tr>
<td>Kuroobi 0.1.0</td><td>v3 (AVX2)</td><td>10.624</td><td>11332733061</td><td>1066711932</td><td><a href="./files/017_ffo40_59_Core_i9-13900K_Kuroobi-0.1.0_v3_32t.txt">Log</a></td>
</tr>
<tr>
<td>Deft Reversi model-v6</td><td>Raptor Lake (AVX2)</td><td>11.669</td><td>10304810448</td><td>883098872</td><td><a href="./files/011_ffo40_59_Core_i9-13900K_Deft_AVX2_32t.txt">Log</a></td>
</tr>
<tr>
<td>Edax AVX 4.5.6.1</td><td>v3 (AVX2)</td><td>23.861</td><td>27593173730</td><td>1156413131</td><td><a href="./files/012_ffo40_59_Core_i9-13900K_Edax-AVX-4.5.6.1_v3_32t.txt">Log</a></td>
</tr>
<tr>
<td>Heath 4.5.5-heath.25</td><td>v3 (AVX2)</td><td>24.015</td><td>24412895384</td><td>1016568619</td><td><a href="./files/013_ffo40_59_Core_i9-13900K_Heath-25_v3_32t.txt">Log</a></td>
</tr>
<tr>
<td>Edax 4.7</td><td>v3 (AVX2)</td><td>24.438</td><td>28042304762</td><td>1147487714</td><td><a href="./files/014_ffo40_59_Core_i9-13900K_Edax-4.7_v3_32t.txt">Log</a></td>
</tr>
<tr>
<td>Edax FM v4.6</td><td>v3 (AVX2)</td><td>44.703</td><td>38353637719</td><td>857965634</td><td><a href="./files/015_ffo40_59_Core_i9-13900K_Edax-FM_v3_32t.txt">Log</a></td>
</tr>
<tr>
<td>Melody Dev-2026-12-21</td><td>AVX2</td><td>49.08&nbsp;</td><td>32126510839</td><td>654494373</td><td><a href="./files/016_ffo40_59_Core_i9-13900K_Melody_AVX2_32t.txt">Log</a></td>
</tr>
</table>
</div>


### Core i9-11900K (16 threads)

The AVX512 edition runs on Core i9-11900K. The results shown are from running with 16 threads.

Note that since the motherboard of the PC with this CPU was replaced after the Egaroucid 7.8.0 benchmarks, causing the CPU itself to run slower, these results are not directly comparable to the 7.8.0 results.

<div class="table_wrapper">
<table class="benchmark ffo-summary">
<tr>
<th>AI</th><th>Edition</th><th>Time (sec)</th><th>Nodes</th><th>NPS</th><th>File</th>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Clang native (AVX512)</td><td>33.757</td><td>14825551788</td><td>439184518</td><td><a href="./files/100_ffo40_59_Core_i9-11900K_Egaroucid_Clang_AVX512_16t.txt">Log</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>AVX512</td><td>38.979</td><td>14874788259</td><td>381610309</td><td><a href="./files/101_ffo40_59_Core_i9-11900K_Egaroucid_AVX512_16t.txt">Log</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>SIMD (AVX2)</td><td>42.889</td><td>14688560476</td><td>342478502</td><td><a href="./files/102_ffo40_59_Core_i9-11900K_Egaroucid_SIMD_16t.txt">Log</a></td>
</tr>
<tr>
<td>Egaroucid 8.0.0</td><td>Generic</td><td>82.629</td><td>14890979230</td><td>180214927</td><td><a href="./files/103_ffo40_59_Core_i9-11900K_Egaroucid_Generic_16t.txt">Log</a></td>
</tr>
<tr>
<td>Neural Reversi 6.4.0</td><td>v4 (AVX512)</td><td>19.011</td><td>11631397408</td><td>611800396</td><td><a href="./files/110_ffo40_59_Core_i9-11900K_Neural-Reversi-6.4.0_v4_16t.txt">Log</a></td>
</tr>
<tr>
<td>Kuroobi 0.1.0</td><td>v4 (AVX512)</td><td>23.906</td><td>10715978423</td><td>448259106</td><td><a href="./files/117_ffo40_59_Core_i9-11900K_Kuroobi-0.1.0_v4_16t.txt">Log</a></td>
</tr>
<tr>
<td>Deft Reversi model-v6</td><td>Rocket Lake (AVX512)</td><td>30.578</td><td>9630661796</td><td>314950975</td><td><a href="./files/111_ffo40_59_Core_i9-11900K_Deft_AVX512_16t.txt">Log</a></td>
</tr>
<tr>
<td>Edax AVX 4.5.6.1</td><td>v4 (AVX512)</td><td>43.545</td><td>26196463684</td><td>601595216</td><td><a href="./files/112_ffo40_59_Core_i9-11900K_Edax-AVX-4.5.6.1_v4_16t.txt">Log</a></td>
</tr>
<tr>
<td>Heath 4.5.5-heath.25</td><td>v4 (AVX512)</td><td>46.813</td><td>23750117345</td><td>507340212</td><td><a href="./files/113_ffo40_59_Core_i9-11900K_Heath-25_v4_16t.txt">Log</a></td>
</tr>
<tr>
<td>Edax 4.7</td><td>v3 (AVX2)</td><td>49.843</td><td>26568103737</td><td>533035807</td><td><a href="./files/114_ffo40_59_Core_i9-11900K_Edax-4.7_v3_16t.txt">Log</a></td>
</tr>
<tr>
<td>Edax FM v4.6</td><td>v4 (AVX512)</td><td>67.392</td><td>26927738407</td><td>399568768</td><td><a href="./files/115_ffo40_59_Core_i9-11900K_Edax-FM_v4_16t.txt">Log</a></td>
</tr>
<tr>
<td>Melody Dev-2026-12-21</td><td>AVX2</td><td>101.48&nbsp;</td><td>30620444284</td><td>301711951</td><td><a href="./files/116_ffo40_59_Core_i9-11900K_Melody_AVX2_16t.txt">Log</a></td>
</tr>
</table>
</div>

## Matches with Fixed Time per Move

Matches were played between Egaroucid 8.0.0 and each AI with the same thinking time per move. Starting positions were selected from [XOT](https://berg.earthlingz.de/xot/index.php). Two games were played simultaneously with colors swapped, and the winner of each pair was determined by the total disc difference. 125 pairs were played at 1 second per move, and 50 pairs were played at 5 seconds per move. Pondering (thinking during the opponent's turn) was disabled. Wins, draws, and losses in the table are the number of pairs from Egaroucid's perspective. Pair win rate is calculated with a draw counted as 0.5 wins.

### 1 second per move

<div class="table_wrapper">
<table class="benchmark fixed-time-results">
<thead>
<tr><th>Opponent</th><th>Pairs</th><th>W</th><th>D</th><th>L</th><th>Pair Win Rate</th><th>Rating Diff</th><th>Avg. Disc Diff (discs/pair)</th></tr>
</thead>
<tbody>
<tr><td>Heath 4.5.5-heath.25</td><td>125</td><td>23</td><td>58</td><td>44</td><td>41.6%</td><td>-58.9</td><td>-0.50</td></tr>
<tr><td>Neural Reversi 6.4.0</td><td>125</td><td>38</td><td>55</td><td>32</td><td>52.4%</td><td>+16.7</td><td>-0.13</td></tr>
<tr><td>Deft Reversi model-v6</td><td>125</td><td>48</td><td>52</td><td>25</td><td>59.2%</td><td>+64.7</td><td>+0.50</td></tr>
<tr><td>Edax FM v4.6</td><td>125</td><td>67</td><td>36</td><td>22</td><td>68.0%</td><td>+130.9</td><td>+1.47</td></tr>
<tr><td>Kuroobi 0.1.0</td><td>125</td><td>73</td><td>31</td><td>21</td><td>70.8%</td><td>+153.9</td><td>+1.57</td></tr>
<tr><td>Edax 4.7</td><td>125</td><td>87</td><td>26</td><td>12</td><td>80.0%</td><td>+240.8</td><td>+2.77</td></tr>
<tr><td>Edax AVX 4.5.6.1</td><td>125</td><td>87</td><td>29</td><td>9</td><td>81.2%</td><td>+254.2</td><td>+3.23</td></tr>
</tbody>
</table>
</div>

### 5 seconds per move

<div class="table_wrapper">
<table class="benchmark fixed-time-results">
<thead>
<tr><th>Opponent</th><th>Pairs</th><th>W</th><th>D</th><th>L</th><th>Pair Win Rate</th><th>Rating Diff</th><th>Avg. Disc Diff (discs/pair)</th></tr>
</thead>
<tbody>
<tr><td>Heath 4.5.5-heath.25</td><td>50</td><td>11</td><td>27</td><td>12</td><td>49.0%</td><td>-6.9</td><td>-0.08</td></tr>
<tr><td>Neural Reversi 6.4.0</td><td>50</td><td>11</td><td>28</td><td>11</td><td>50.0%</td><td>0.0</td><td>-0.08</td></tr>
<tr><td>Deft Reversi model-v6</td><td>50</td><td>17</td><td>28</td><td>5</td><td>62.0%</td><td>+85.0</td><td>+0.68</td></tr>
<tr><td>Edax FM v4.6</td><td>50</td><td>18</td><td>27</td><td>5</td><td>63.0%</td><td>+92.5</td><td>+0.88</td></tr>
<tr><td>Kuroobi 0.1.0</td><td>50</td><td>22</td><td>22</td><td>6</td><td>66.0%</td><td>+115.2</td><td>+0.88</td></tr>
<tr><td>Edax 4.7</td><td>50</td><td>27</td><td>21</td><td>2</td><td>75.0%</td><td>+190.8</td><td>+1.52</td></tr>
<tr><td>Edax AVX 4.5.6.1</td><td>50</td><td>26</td><td>21</td><td>3</td><td>73.0%</td><td>+172.8</td><td>+1.76</td></tr>
</tbody>
</table>
</div>
