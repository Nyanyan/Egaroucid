# Egaroucid 6.3.0 Benchmarks

## The FFO endgame test suite

<a href="http://radagast.se/othello/ffotest.html" target="_blank" el=”noopener noreferrer”>The FFO endgame test suite</a> is a common benchmark for endgame searching. Computer completely solves each testcase, and find the best move. This benchmark evaluates the exact time for searching and the speed (NPS: Nodes Per Second).

I used Core i9-11900K for testing.

### Egaroucid for Console 6.3.0 Windows x64 SIMD

In this testcase, Egaroucid is faster than Edax 4.4


#### Core i9 13900K @ 32 threads

<div class="table_wrapper"><table class="benchmark ffo-positions">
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
<td>0.035</td>
<td>15604674</td>
<td>445847828</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.072</td>
<td>21714114</td>
<td>301584916</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.125</td>
<td>55433043</td>
<td>443464344</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>g3</td>
<td>-12</td>
<td>0.200</td>
<td>89692254</td>
<td>448461270</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>b8</td>
<td>-14</td>
<td>0.088</td>
<td>24244680</td>
<td>275507727</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.534</td>
<td>388512222</td>
<td>727550977</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.184</td>
<td>80077492</td>
<td>435203760</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.094</td>
<td>18628708</td>
<td>198177744</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.513</td>
<td>182960049</td>
<td>356647269</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.463</td>
<td>215949781</td>
<td>466414213</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>2.479</td>
<td>1217607890</td>
<td>491168975</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>1.159</td>
<td>631334502</td>
<td>544723470</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>1.070</td>
<td>487586489</td>
<td>455688307</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>4.997</td>
<td>3151318045</td>
<td>630641994</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>7.016</td>
<td>4395595386</td>
<td>626510174</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>18.849</td>
<td>10046955374</td>
<td>533023257</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>2.567</td>
<td>810031220</td>
<td>315555597</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>3.625</td>
<td>1674272788</td>
<td>461868355</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>3.358</td>
<td>1332068570</td>
<td>396685101</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>e8</td>
<td>+64</td>
<td>0.507</td>
<td>7987052</td>
<td>15753554</td>
</tr>
<tr>
<td>All</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>47.935</td>
<td>24847574333</td>
<td>518359744</td>
</tr>
    </table></div>


#### Core i9 11900K @ 19 threads

<div class="table_wrapper"><table class="benchmark ffo-positions">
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
<td>0.044</td>
<td>15494702</td>
<td>352152318</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.073</td>
<td>21124820</td>
<td>289381095</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.146</td>
<td>49745915</td>
<td>340725445</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>g3</td>
<td>-12</td>
<td>0.295</td>
<td>87066413</td>
<td>295140383</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>b8</td>
<td>-14</td>
<td>0.101</td>
<td>23486569</td>
<td>232540287</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.922</td>
<td>392855585</td>
<td>426090656</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.245</td>
<td>81888822</td>
<td>334240089</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.097</td>
<td>18401427</td>
<td>189705432</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.689</td>
<td>159793545</td>
<td>231920965</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.624</td>
<td>181557049</td>
<td>290956809</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>4.204</td>
<td>1189348649</td>
<td>282908812</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>1.467</td>
<td>483533396</td>
<td>329606950</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>1.348</td>
<td>407229019</td>
<td>302098678</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>7.136</td>
<td>2544121571</td>
<td>356519278</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>11.849</td>
<td>4096311418</td>
<td>345709462</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>31.535</td>
<td>9377874772</td>
<td>297379888</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>4.024</td>
<td>779372741</td>
<td>193681098</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>6.232</td>
<td>1625097679</td>
<td>260766636</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>5.262</td>
<td>1234742124</td>
<td>234652627</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>e8</td>
<td>+64</td>
<td>0.323</td>
<td>6779185</td>
<td>20988188</td>
</tr>
<tr>
<td>All</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>76.616</td>
<td>22775825401</td>
<td>297272442</td>
</tr>
    </table></div>


### Egaroucid for Console 6.3.0 Windows x64 Generic

Without speedup by SIMD

#### Core i9 13900K @ 32 threads

<div class="table_wrapper"><table class="benchmark ffo-positions">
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
<td>0.052</td>
<td>15106413</td>
<td>290507942</td>
</tr>
<tr>
<td>#41</td>
<td>22</td>
<td>h4</td>
<td>+0</td>
<td>0.081</td>
<td>24801349</td>
<td>306189493</td>
</tr>
<tr>
<td>#42</td>
<td>22</td>
<td>g2</td>
<td>+6</td>
<td>0.150</td>
<td>50172927</td>
<td>334486180</td>
</tr>
<tr>
<td>#43</td>
<td>23</td>
<td>g3</td>
<td>-12</td>
<td>0.255</td>
<td>82187995</td>
<td>322305862</td>
</tr>
<tr>
<td>#44</td>
<td>23</td>
<td>b8</td>
<td>-14</td>
<td>0.107</td>
<td>22195794</td>
<td>207437327</td>
</tr>
<tr>
<td>#45</td>
<td>24</td>
<td>b2</td>
<td>+6</td>
<td>0.815</td>
<td>380144157</td>
<td>466434548</td>
</tr>
<tr>
<td>#46</td>
<td>24</td>
<td>b3</td>
<td>-8</td>
<td>0.241</td>
<td>85114614</td>
<td>353172672</td>
</tr>
<tr>
<td>#47</td>
<td>25</td>
<td>g2</td>
<td>+4</td>
<td>0.099</td>
<td>19198079</td>
<td>193919989</td>
</tr>
<tr>
<td>#48</td>
<td>25</td>
<td>f6</td>
<td>+28</td>
<td>0.469</td>
<td>114869257</td>
<td>244923788</td>
</tr>
<tr>
<td>#49</td>
<td>26</td>
<td>e1</td>
<td>+16</td>
<td>0.713</td>
<td>281038454</td>
<td>394163329</td>
</tr>
<tr>
<td>#50</td>
<td>26</td>
<td>d8</td>
<td>+10</td>
<td>3.454</td>
<td>1216391164</td>
<td>352168837</td>
</tr>
<tr>
<td>#51</td>
<td>27</td>
<td>e2</td>
<td>+6</td>
<td>1.435</td>
<td>545231458</td>
<td>379952235</td>
</tr>
<tr>
<td>#52</td>
<td>27</td>
<td>a3</td>
<td>+0</td>
<td>1.472</td>
<td>537958037</td>
<td>365460622</td>
</tr>
<tr>
<td>#53</td>
<td>28</td>
<td>d8</td>
<td>-2</td>
<td>7.140</td>
<td>3299644180</td>
<td>462135039</td>
</tr>
<tr>
<td>#54</td>
<td>28</td>
<td>c7</td>
<td>-2</td>
<td>10.769</td>
<td>4876521617</td>
<td>452829567</td>
</tr>
<tr>
<td>#55</td>
<td>29</td>
<td>g6</td>
<td>+0</td>
<td>27.897</td>
<td>10569469395</td>
<td>378874767</td>
</tr>
<tr>
<td>#56</td>
<td>29</td>
<td>h5</td>
<td>+2</td>
<td>3.069</td>
<td>719993903</td>
<td>234602118</td>
</tr>
<tr>
<td>#57</td>
<td>30</td>
<td>a6</td>
<td>-10</td>
<td>5.701</td>
<td>2212611193</td>
<td>388109312</td>
</tr>
<tr>
<td>#58</td>
<td>30</td>
<td>g1</td>
<td>+4</td>
<td>4.413</td>
<td>1364387596</td>
<td>309174619</td>
</tr>
<tr>
<td>#59</td>
<td>34</td>
<td>e8</td>
<td>+64</td>
<td>0.500</td>
<td>8602311</td>
<td>17204622</td>
</tr>
<tr>
<td>All</td>
<td>-</td>
<td>-</td>
<td>-</td>
<td>68.832</td>
<td>26425639893</td>
<td>383915038</td>
</tr>
    </table></div>





## Play against Edax 4.4

<a href="https://github.com/abulmo/edax-reversi" target="_blank" el=”noopener noreferrer”>Edax 4.4</a> is one of the best Othello AI in the world.

If I set the game from the very beginning, same line appears a lot. To avoid this, I set the game from many different near-draw lines.

I used <a href="https://berg.earthlingz.de/xot/index.php" target="_blank" el=”noopener noreferrer”>XOT</a> for its testcases.

No opening books used.

If Egaroucid Win Ratio is over 0.5, then Egaroucid wins more than Edax do. "Black" and "White" means Egaroucid played black/white. In all conditions, Egaroucid is stronger than Edax.

<div class="table_wrapper"><table class="benchmark match-results-legacy">
<tr>
<th>Level</th>
<th>Egaroucid win</th>
<th>Draw</th>
<th>Edax Win</th>
<th>Egaroucid Win Ratio</th>
</tr>
<tr>
<td>1</td>
<td>1227(Black: 591 White: 636)</td>
<td>46(Black: 20 White: 26)</td>
<td>727(Black: 389 White: 338)</td>
<td>0.628</td>
</tr>
<tr>
<td>5</td>
<td>1154(Black: 593 White: 561)</td>
<td>87(Black: 45 White: 42)</td>
<td>759(Black: 362 White: 397)</td>
<td>0.603</td>
</tr>
<tr>
<td>10</td>
<td>1050(Black: 599 White: 451)</td>
<td>237(Black: 107 White: 130)</td>
<td>713(Black: 294 White: 419)</td>
<td>0.596</td>
</tr>
<tr>
<td>15</td>
<td>302(Black: 162 White: 140)</td>
<td>114(Black: 51 White: 63)</td>
<td>184(Black: 87 White: 97)</td>
<td>0.621</td>
</tr>
    </table></div>


