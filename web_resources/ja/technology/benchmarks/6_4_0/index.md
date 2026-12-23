# Egaroucid 6.4.0 ベンチマーク

## The FFO endgame test suite

<a href="http://radagast.se/othello/ffotest.html" target="_blank" el=”noopener noreferrer”>The FFO endgame test suite</a>はオセロAIの終盤探索力の指標として広く使われるベンチマークです。各テストケースを完全読みし、最善手を計算します。探索時間と訪問ノード数を指標に性能を評価します。NPSはNodes Per Secondの略で、1秒あたりの訪問ノード数を表します。

### Egaroucid for Console 6.4.0 Windows x64 SIMD


#### Core i9 13900K @ 32並列

<div class="table_wrapper"><table class="benchmark ffo-positions">
<tr>
<th>番号</th>
<th>深さ</th>
<th>最善手</th>
<th>評価値</th>
<th>時間(秒)</th>
<th>ノード数</th>
<th>NPS</th>
</tr>
<tr>
<td>#40</td>
<td>20</td>
<td>a2</td>
<td>+38</td>
<td>0.037</td>
<td>18551129</td>
<td>501381864</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.063</td>
<td>26869773</td>
<td>426504333</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.123</td>
<td>71405077</td>
<td>580529081</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>g3</td>
<td>-12</td>
<td>0.183</td>
<td>102405636</td>
<td>559593639</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>b8</td>
<td>-14</td>
<td>0.071</td>
<td>21069844</td>
<td>296758366</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.466</td>
<td>416937288</td>
<td>894715210</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.177</td>
<td>92389718</td>
<td>521975807</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.091</td>
<td>23819448</td>
<td>261752175</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.353</td>
<td>168442255</td>
<td>477173526</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.460</td>
<td>319391867</td>
<td>694330145</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>1.629</td>
<td>1145908606</td>
<td>703442974</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>0.855</td>
<td>587578234</td>
<td>687226004</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>0.688</td>
<td>440750924</td>
<td>640626343</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>3.701</td>
<td>2689891689</td>
<td>726801320</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>5.462</td>
<td>5001985645</td>
<td>915779136</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>14.020</td>
<td>10545655917</td>
<td>752186584</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>1.855</td>
<td>918717949</td>
<td>495265740</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>2.950</td>
<td>1918737622</td>
<td>650419532</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>2.433</td>
<td>1364592150</td>
<td>560868125</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>e8</td>
<td>+64</td>
<td>0.469</td>
<td>6199035</td>
<td>13217558</td>
</tr>
<tr>
<td>全体</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>36.086</td>
<td>25881299806</td>
<td>717211656</td>
</tr>
    </table></div>



### Egaroucid for Console 6.4.0 Windows x64 Generic

SIMDによる高速化をしていないバージョンです。

#### Core i9 13900K @ 32並列

<div class="table_wrapper"><table class="benchmark ffo-positions">
<tr>
<th>番号</th>
<th>深さ</th>
<th>最善手</th>
<th>評価値</th>
<th>時間(秒)</th>
<th>ノード数</th>
<th>NPS</th>
</tr>
<tr>
<td>#40</td>
<td>20</td>
<td>a2</td>
<td>+38</td>
<td>0.040</td>
<td>15910301</td>
<td>397757525</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.086</td>
<td>24980177</td>
<td>290467174</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.187</td>
<td>78603581</td>
<td>420340005</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>c7</td>
<td>-12</td>
<td>0.167</td>
<td>66554688</td>
<td>398531065</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>d2</td>
<td>-14</td>
<td>0.075</td>
<td>13925836</td>
<td>185677813</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.730</td>
<td>404624370</td>
<td>554279958</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.238</td>
<td>85301685</td>
<td>358410441</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.091</td>
<td>22426387</td>
<td>246443813</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.508</td>
<td>174331347</td>
<td>343171942</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.756</td>
<td>389448889</td>
<td>515144033</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>2.549</td>
<td>1151727651</td>
<td>451835092</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>1.231</td>
<td>560750484</td>
<td>455524357</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>1.165</td>
<td>516146220</td>
<td>443043965</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>6.587</td>
<td>3314489603</td>
<td>503186519</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>8.898</td>
<td>5070789929</td>
<td>569879740</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>22.012</td>
<td>10713139055</td>
<td>486695395</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>2.810</td>
<td>1037039643</td>
<td>369053253</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>5.860</td>
<td>2882233211</td>
<td>491848670</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>3.672</td>
<td>1454112944</td>
<td>396000257</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>e8</td>
<td>+64</td>
<td>0.522</td>
<td>7485471</td>
<td>14339982</td>
</tr>
<tr>
<td>全体</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>58.184</td>
<td>27984021472</td>
<td>480957333</td>
</tr>
    </table></div>










## Edax 4.4との対戦

現状世界最強とも言われるオセロAI、<a href="https://github.com/abulmo/edax-reversi" target="_blank" el=”noopener noreferrer”>Edax 4.4</a>との対戦結果です。

初手からの対戦では同じ進行ばかりになって評価関数の強さは計測できないので、初期局面から8手進めた互角に近いと言われる状態から打たせて勝敗を数えました。このとき、同じ進行に対して両者が必ず先手と後手の双方を1回ずつ持つようにしました。こうすることで、両者の強さが全く同じであれば勝率は50%となるはずです。

テストには<a href="https://berg.earthlingz.de/xot/index.php" target="_blank" el=”noopener noreferrer”>XOT</a>に収録されている局面を使用しました。

bookは双方未使用です。

Egaroucid勝率が0.5を上回っていればEgaroucidがEdaxに勝ち越しています。また、カッコ内の数字はEgaroucidが黒番/白番のときのそれぞれの値です。全ての条件でEgaroucidが勝ち越しています。

バージョン6.3.0までは引き分けを省いて(勝ち)/(勝ち+負け)で勝率を計算していましたが、一般的ではなかったので、バージョン6.4.0からは引き分けを0.5勝として(勝ち+0.5*引き分け)/(勝ち+引き分け+負け)で計算しました。

<div class="table_wrapper"><table class="benchmark match-results-legacy">
<tr>
<th>レベル</th>
<th>Egaroucid勝ち</th>
<th>引分</th>
<th>Edax勝ち</th>
<th>Egaroucid勝率</th>
</tr>
<tr>
<td>1</td>
<td>1246(黒: 602 白: 644)</td>
<td>59(黒: 29 白: 30)</td>
<td>695(黒: 369 白: 326)</td>
<td>0.638</td>
</tr>
<tr>
<td>5</td>
<td>1152(黒: 586 白: 566)</td>
<td>101(黒: 50 白: 51)</td>
<td>747(黒: 364 白: 383)</td>
<td>0.601</td>
</tr>
<tr>
<td>10</td>
<td>1062(黒: 623 白: 439)</td>
<td>223(黒: 97 白: 126)</td>
<td>715(黒: 280 白: 435)</td>
<td>0.587</td>
</tr>
<tr>
<td>15</td>
<td>480(黒: 234 白: 246)</td>
<td>159(黒: 74 白: 85)</td>
<td>361(黒: 192 白: 169)</td>
<td>0.559</td>
</tr>
<tr>
<td>21</td>
<td>86(黒: 56 白: 30)</td>
<td>52(黒: 25 白: 27)</td>
<td>62(黒: 19 白: 43)</td>
<td>0.560</td>
</tr>
    </table></div>


