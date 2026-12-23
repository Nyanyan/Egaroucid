# Egaroucid 7.0.0 Benchmarks

## The FFO endgame test suite

<a href="http://radagast.se/othello/ffotest.html" target="_blank" el=”noopener noreferrer”>The FFO endgame test suite</a> is a common benchmark for endgame searching. Computer completely solves each testcase, and find the best move. This benchmark evaluates the exact time for searching and the speed (NPS: Nodes Per Second).

### Egaroucid for Console 7.0.0 Windows x64 SIMD


#### Core i9 13900K @ 32 threads

<div class="table_wrapper">
<table class="benchmark ffo-positions">
<tr>
<th>No.</th>
<th>Depth</th>
<th>Best Move</th>
<th>Score</th>
<th>Time (sec)</th>
<th>Nodes</th>
<th>NPS</th>
</tr>
<tr>
<td>#40</td>
<td>20</td>
<td>a2</td>
<td>+38</td>
<td>0.016</td>
<td>13095826</td>
<td>818489125</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.054</td>
<td>31733978</td>
<td>587666259</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.066</td>
<td>49405340</td>
<td>748565757</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>c7</td>
<td>-12</td>
<td>0.149</td>
<td>118010790</td>
<td>792018724</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>d2</td>
<td>-14</td>
<td>0.041</td>
<td>18079308</td>
<td>440958731</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.291</td>
<td>322619250</td>
<td>1108657216</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.134</td>
<td>90700458</td>
<td>676869089</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.100</td>
<td>88624182</td>
<td>886241820</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.218</td>
<td>157234062</td>
<td>721257165</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.464</td>
<td>399676639</td>
<td>861372066</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>0.947</td>
<td>755470579</td>
<td>797751403</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>0.432</td>
<td>386349187</td>
<td>894326821</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>0.483</td>
<td>403634351</td>
<td>835681886</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>2.562</td>
<td>2519470056</td>
<td>983399709</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>3.984</td>
<td>3983373384</td>
<td>999842716</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>12.398</td>
<td>11082195535</td>
<td>893869618</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>1.404</td>
<td>1017876893</td>
<td>724983542</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>3.098</td>
<td>2871440500</td>
<td>926869109</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>1.827</td>
<td>1556662686</td>
<td>852032121</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>h4</td>
<td>+64</td>
<td>0.054</td>
<td>17365258</td>
<td>321578851</td>
</tr>
<tr>
<td>All</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>28.722</td>
<td>25883018262</td>
<td>901156544</td>
</tr>
</table>
</div>




### Egaroucid for Console 7.0.0 Windows x64 Generic

Without speedup by SIMD

#### Core i9 13900K @ 32 threads

<div class="table_wrapper">
<table class="benchmark ffo-positions">
<tr>
<th>No.</th>
<th>Depth</th>
<th>Best Move</th>
<th>Score</th>
<th>Time (sec)</th>
<th>Nodes</th>
<th>NPS</th>
</tr>
<tr>
<td>#40</td>
<td>20</td>
<td>a2</td>
<td>+38</td>
<td>0.029</td>
<td>13745836</td>
<td>473994344</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.089</td>
<td>32685564</td>
<td>367253528</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.117</td>
<td>51731192</td>
<td>442146940</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>c7</td>
<td>-12</td>
<td>0.242</td>
<td>114425926</td>
<td>472834404</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>d2</td>
<td>-14</td>
<td>0.069</td>
<td>18898575</td>
<td>273892391</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.506</td>
<td>317687190</td>
<td>627840296</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.203</td>
<td>84792202</td>
<td>417695576</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.089</td>
<td>24700626</td>
<td>277535123</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.407</td>
<td>195897969</td>
<td>481321791</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.677</td>
<td>327109235</td>
<td>483174645</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>1.733</td>
<td>788308775</td>
<td>454881001</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>1.088</td>
<td>634944238</td>
<td>583588454</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>0.826</td>
<td>407859964</td>
<td>493777196</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>4.270</td>
<td>2456352890</td>
<td>575258288</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>6.384</td>
<td>3801732457</td>
<td>595509470</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>20.773</td>
<td>11459161935</td>
<td>551637314</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>2.391</td>
<td>1041524297</td>
<td>435601964</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>4.686</td>
<td>2579060408</td>
<td>550375673</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>3.607</td>
<td>1855300695</td>
<td>514361157</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>h4</td>
<td>+64</td>
<td>0.089</td>
<td>17164869</td>
<td>192863696</td>
</tr>
<tr>
<td>All</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>48.275</td>
<td>26223084843</td>
<td>543202172</td>
</tr>
</table>
</div>



## Play against Edax 4.4

<a href="https://github.com/abulmo/edax-reversi" target="_blank" el=”noopener noreferrer”>Edax 4.4</a> is one of the best Othello AI in the world.

If I set the game from the very beginning, same line appears a lot. To avoid this, I set the game from many different near-draw lines.

I used <a href="https://berg.earthlingz.de/xot/index.php" target="_blank" el=”noopener noreferrer”>XOT</a> for its testcases.

No opening books used.

If Egaroucid Win Ratio is over 0.5, then Egaroucid wins more than Edax do. "Black" and "White" means Egaroucid played black/white. In all conditions, Egaroucid is stronger than Edax.

<table class="benchmark match-results-legacy">
<tr>
<th>Level</th>
<th>Egaroucid win</th>
<th>Draw</th>
<th>Edax Win</th>
<th>Egaroucid Win Ratio</th>
</tr>
<tr>
<td>1</td>
<td>1217(Black: 589 White: 628)</td>
<td>47(Black: 17 White: 30)</td>
<td>736(Black: 394 White: 342)</td>
<td>0.620</td>
</tr>
<tr>
<td>5</td>
<td>1189(Black: 599 White: 590)</td>
<td>108(Black: 54 White: 54)</td>
<td>703(Black: 347 White: 356)</td>
<td>0.622</td>
</tr>
<tr>
<td>10</td>
<td>904(Black: 500 White: 404)</td>
<td>236(Black: 120 White: 116)</td>
<td>860(Black: 380 White: 480)</td>
<td>0.511</td>
</tr>
<tr>
<td>15</td>
<td>232(Black: 128 White: 104)</td>
<td>94(Black: 43 White: 51)</td>
<td>174(Black: 79 White: 95)</td>
<td>0.558</td>
</tr>
<tr>
<td>21</td>
<td>81(Black: 49 White: 32)</td>
<td>60(Black: 30 White: 30)</td>
<td>59(Black: 21 White: 38)</td>
<td>0.555</td>
</tr>
</table>



