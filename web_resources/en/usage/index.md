# How to use Egaroucid

**This page was machine translated from [the Japanese version](../../ja/usage/). Please refer to [the Japanese version](../../ja/usage/) for the official content.**

This is the official documentation for the Othello AI Egaroucid. It briefly introduces how to use each feature. The content of this page is aligned with the latest version, but updates may not always be up to date.

Last updated: 2026/12/21 Egaroucid 8.0.0

The paths in this guide assume you installed Egaroucid. If you use the portable version, replace the Egaroucid folder in Documents with the <code>document</code> folder next to the executable.

INSERT_TABLE_OF_CONTENTS_HERE

## Reference Links

This page only explains how to use each feature, but another page has been written about how to actually utilize those features. It will be updated as needed.

<ul>
    <li><a href="./book">Detailed Explanation of Book</a>: Explained everything from the structure of the Book to how to learn it.</li>
</ul>

## How to Read the Screen

This section explains how to read the screen in five parts.

<div class="centering_box">
    <img class="pic2" src="img/screen.png">
</div>

From version 7.8.2, Egaroucid automatically saves the window size and position when you close it, then restores them the next time it starts. If the saved position cannot be displayed on the current monitor, it starts at the conventional position.

### Board

This is the Othello board. You can display legal moves (where you can play), evaluation values, and more. You can make a move by clicking directly on a square.

<div class="centering_box">
    <img class="pic2" src="img/board.png">
</div>

<ul>
    <li><a href="#Display_Display on Legal Moves > Disc Difference Evaluation">You can display evaluation values.</a></li>
    <li><a href="#Display_Display on Legal Moves > Umigame Number">You can display the Umigame number.</a></li>
    <li><a href="#Input/Output">You can input and output game records, board positions, etc.</a></li>
    <li><a href="#Input/Output_Output > Screenshot">There is a function to take a screenshot of just the board.</a></li>
</ul>


### Game Information

This area displays information related to the board and the AI.

It shows the move number, whose turn it is, the disc counts, the <a href="#Display_Display in Information Area > Opening">opening name</a>, the <a href="#Settings_Level">AI level</a>, the <a href="#Display_Display in Information Area > Best Line">line of play the AI expects</a>, the timers for Black and White, and the game status.

When the AI is set not to make moves for either Black or White, the turn display shows that it is in analysis mode.

<div class="centering_box">
    <img class="pic2" src="img/game_info.png">
</div>

### Graph

This displays a graph showing the game's situation, etc.

The horizontal axis is the number of moves (from 0 to 60), and the vertical axis is the position (disc difference).

The graph is even at 0 in the middle, Black is advantageous when it goes up, and White is advantageous when it goes down.

The value on the vertical axis represents the predicted final disc difference. Specifically, it is the value of "which player will win by how many more discs if both players continue to make the best moves from this position."

<div class="centering_box">
    <img class="pic2" src="img/graph_area.png">
</div>
The graph is normally set to show the game's situation, but it can also be set to display the cumulative disc loss for both players.


<ul>
    <li><a href="#Display_Show/Hide Graph">You can hide the graph during a game.</a></li>
    <li><a href="#Game_Analyze">By analyzing the game, you can calculate the values of all positions at once.</a></li>
    <li><a href="#Display_Display on Legal Moves > Disc Difference Evaluation">It is automatically updated when you advance the board with hints displayed.</a></li>
    <li><a href="#Operate_Forward/Backward">You can drag the white vertical line to go back and forth between positions.</a></li>
</ul>



### Menu

Performs various operations.

Since there are various functions, this site will introduce the functions according to the menu structure.

### Log

Displays the AI's calculation process, etc. The user doesn't need to worry too much about it, but the calculation process is displayed in detail, so it may be easy to understand what calculations are being performed. It may also provide a hint for a solution if there is a problem.

<ul>
    <li><a href="#Display_Log">You can turn off the log display.</a></li>
</ul>



## Game

These are the functions that can be accessed from here in the menu.

<div class="centering_box">
    <img class="pic2" src="img/menu_game.png">
</div>

### New Game (Human vs. Human)

Resets the board to the initial state. Since the AI is set not to make moves, humans can proceed to play as is. It is intended to be used when arranging stones or for games between humans.

Press Ctrl+N to start a new game between two human players.

<ul>
    <li><a href="#Settings_AI Move Settings">You can also have the AI make moves from the middle of the game.</a></li>
</ul>


### New Game (Human Black)

Resets the board to the initial state and starts a game with a human as Black and the AI as White. It can be used for playing games, but it is also intended for simply arranging stones.

<ul>
    <li><a href="#Settings_AI Move Settings">You can change the turn for the AI to make a move from the middle of the game.</a></li>
    <li><a href="#Settings_AI Move Settings">You can set it to human vs. human / AI vs. AI from the middle of the game.</a></li>
</ul>


### New Game (Human White)

Resets the board to the initial state and starts a game with the AI as Black and a human as White.

Since the AI makes the first move, a game start button will appear in the upper right corner of the screen. Press it to start the game.

<div class="centering_box">
    <img class="pic2" src="img/game_start_game_button.png">
</div>
<ul>
    <li><a href="#Settings_AI Move Settings">You can change the turn for the AI to make a move from the middle of the game.</a></li>
    <li><a href="#Settings_AI Move Settings">You can set it to human vs. human / AI vs. AI from the middle of the game.</a></li>
</ul>


### New Self-Play

Resets the board to the initial state and has the AI play against itself.

A game start button will appear in the upper right corner of the screen. Press it to start the game.

<div class="centering_box">
    <img class="pic2" src="img/game_start_game_button.png">
</div>
<ul>
    <li><a href="#Settings_AI Move Settings">You can change the turn for the AI to make a move from the middle of the game.</a></li>
    <li><a href="#Settings_AI Move Settings">You can set it to human vs. human / AI vs. AI from the middle of the game.</a></li>
</ul>


### Analyze

Analyzes the game.

It recalculates the evaluation value for each move and draws it on the graph. It is easy to see where a bad move was made.



### Game Information

You can view information about the game (player name, memo). You cannot edit it on this screen, so if you want to edit it, please press the edit button.

When you open a game from the <a href="#Input/Output_Game Library">Game Library</a>, you can view the player names and memo saved with it.

If the player name or memo is long, you can scroll with the scroll bar or mouse wheel.

<div class="centering_box">
    <img class="pic2" src="img/game_information.png">
</div>




## Settings

These are the functions that can be accessed from here in the menu.

<div class="centering_box">
    <img class="pic2" src="img/settings.png">
</div>



### Use Book

You can choose whether or not to use the book for AI moves and hint calculations.

A book is a pre-calculated evaluation value for a position.

<ul>
    <li><a href="#Book_Book Operation > Book Learning">You can automatically extend the book.</a></li>
    <li><a href="#Book_Book Operation > Edit with Right Click">You can manually correct the book.</a></li>
    <li><a href="#Book_File Operation > Reference Book">You can specify the book file.</a></li>
    <li><a href="#Book_File Operation > Merge Book">You can merge books.</a></li>
</ul>


### Make AI Lose Discs

This is a setting that makes the AI play bad moves probabilistically. By turning the checkbox on and off, you can quickly switch between the setting where only the best move is played and the setting where disc loss is allowed.

The setting allows you to adjust how much disc loss the AI is allowed to make. From version 7.8.1, it is possible to finely adjust how much disc loss is allowed according to the progress of the game. For example, you can set it to make small disc losses in the opening to create variation, play almost perfectly in the mid-game, and occasionally make larger disc losses in the endgame.

The settings can be saved as profiles. You can switch settings for each purpose, such as for practice, for weaker games, or for games with increased randomness.

<div class="centering_box">
    <img class="pic2" src="img/accept_ai_loss.png">
    <img class="pic2" src="img/ai_loss_profile.png">
</div>



### Level

You can set the AI's level.

The AI level controls three aspects of the search.

<ul>
    <li>How far ahead the AI looks in the midgame</li>
    <li>When it starts searching to the end of the game</li>
    <li>The confidence threshold for pruning</li>
</ul>

At higher levels the AI searches deeper in the midgame, starts searching to the end sooner, and generally evaluates positions more accurately.

The level set here is used for all of <a href="#Settings_AI Move Settings">AI moves</a>, <a href="#Display_Display on Legal Moves > Disc Difference Evaluation">hint display</a>, <a href="#Game_Analyze">game analysis</a>, and Book learning.

The graph labels the pruning threshold as "Probability". This setting controls how much of the search tree the AI skips using Multi-ProbCut. A lower percentage means more aggressive pruning. At 100%, Multi-ProbCut skips no branches.

The <a href="#How to Read the Screen_Graph">graph area</a> shows the search settings for each level. The example below shows level 27.

<ul>
    <li>Through move 23, the AI looks 27 moves ahead with the probability set to 74%.</li>
    <li>Starting at move 24, it searches to the end of the game.</li>
    <li>The endgame search starts at 88%. On move 32 it reaches 100%, giving an exact result.</li>
</ul>

This is easy to understand because it is drawn on top of the graph, showing what kind of search the points on the graph are the result of.

<div class="centering_box">
    <img class="pic2" src="img/graph_area.png">
</div>


### Number of Threads

Here, you can set the settings for parallel computing.

If your CPU is $X$ cores and $Y$ threads, I think setting it to a value close to $Y$ will make it faster.

By default, Egaroucid uses one thread per logical CPU, up to 32 threads. You can set the number of threads manually from 1 to 48.



### Hash Level

Egaroucid saves some search results during search. You can decide the size of that storage area. Making it larger will increase memory consumption and increase the possibility of faster searches when performing deep searches.

The table shows how much memory the hash table uses at each level. If there is too little free physical memory for level 30, Egaroucid lowers the maximum level you can select.

<div class="table_wrapper">
<table>
<tr>
<th>Hash Level</th>
<th>Memory Consumption (GiB)</th>
</tr>
<tr>
<td>25</td>
<td>1</td>
</tr>
<tr>
<td>26</td>
<td>2</td>
</tr>
<tr>
<td>27</td>
<td>4</td>
</tr>
<tr>
<td>28</td>
<td>8</td>
</tr>
<tr>
<td>29</td>
<td>16</td>
</tr>
<tr>
<td>30</td>
<td>32</td>
</tr>
</table>
</div>

For endgame searches, I think hash level 25 is sufficient up to about 25 moves. In the author's environment, it becomes slightly faster to set the hash level to 27 or higher when it exceeds 30 moves. I don't feel much benefit from hash level 28 or higher, but I've made it possible to set it just in case.

Internally, if the hash level is $X$, a hash table is created that can store $2^X$ positions.



### AI Move Settings

You can change the AI's move settings even during a game by using "AI makes a move for Black" and "AI makes a move for White".

If you uncheck both, it will become a human vs. human game from the middle (just arranging stones).

I have assigned shortcut keys B (AI makes a move for Black) and W (AI makes a move for White).

<ul>
    <li><a href="#Game">You can set it with one click at the start of the game.</a></li>
</ul>


### Pause on Pass

This is a setting for whether a human should explicitly press a button to indicate a pass when it is the human's turn to pass in a human vs. AI game. The figure below shows when this mode is on, and it is Black's (human's) turn, but there is no place to put a stone, so a pass button appears.

<div class="centering_box">
    <img class="pic2" src="img/pass_button.png">
</div>


### Force AI Opening

You can force the AI to play a certain opening. When playing against the AI, if there is a particular opening you want to practice, you can register it to practice that opening intensively. By turning the checkbox on and off, you can quickly switch between forcing the opening and not.

<div class="centering_box">
    <img class="pic2" src="img/force_ai_opening.png">
</div>

The opening to be forced can be freely set from "Force AI Opening > Opening Settings". You can register an opening by pressing the "Add" button, entering your desired opening, and pressing the "Register" button. Note that if the game record is incorrect, the register button will be grayed out and cannot be pressed.

<div class="centering_box">
    <img class="pic2" src="img/force_ai_opening_setting.png">
    <img class="pic2" src="img/force_ai_opening_setting2.png">
</div>

Each opening can be divided into folders with arbitrary names. You can also create folders within folders, and you can move folders and openings to the parent folder.

<div class="centering_box">
    <img class="pic2" src="img/force_ai_opening_setting3.png">
    <img class="pic2" src="img/force_ai_opening_setting4.png">
</div>

Pressing the X button in the upper left of a registered opening will delete the registration of that opening. The checkbox on the right allows you to not select that opening without deleting it. You can also edit it with the pencil button on the right.

You can set a "weight" for each opening. If multiple openings are registered in a folder, which opening is chosen is determined probabilistically, but the larger the weight, the higher the probability that that opening will be chosen. Specifically, when a certain board position appears in the registered openings and there are multiple registered moves, if the set of weights of those moves is {W} and the weight of a move $m$ is $w$, then

Probability of choosing $m = \frac{w}{\sum{\{W\}}}$

In addition, the weight attached to a folder represents the probability of choosing a move within that folder.

In other words, in the example of the image below, if the probability of choosing a parallel move is 1, a vertical move is chosen with a probability of 5. A diagonal move is not chosen because it is turned off by the checkbox. Once a vertical or parallel move is determined probabilistically, the same process is repeated within that folder to determine the final move to be chosen.

<div class="centering_box">
    <img class="pic2" src="img/force_ai_opening_setting5.png">
</div>

When tracing a forced opening, "Forcing" is displayed in the information area. From version 7.8.1, the state of tracing a registered opening, the state where the user has deviated from the opening, and the state where the registered opening has finished to the end are displayed more clearly.

Note that if both the <a href="#Settings_Make AI Lose Discs">Make AI Lose Discs</a> setting and Force AI Opening are on, Force AI Opening takes precedence.

<div class="centering_box">
    <img class="pic2" src="img/force_ai_opening_setting6.png">
</div>



### AI Profile

You can save various settings as profiles and switch between them later. This is useful when you want separate settings for different purposes, such as games, analysis, or streaming.

When you switch profiles, the settings saved in that profile are loaded. If you frequently switch certain settings, it is convenient to keep them in separate profiles.

When you change AI settings, an overwrite-save button for the profile appears. Pressing this button lets you easily overwrite the profile.

From version 7.8.2, you can choose how AI profiles are automatically saved. If you choose "Overwrite Save," Egaroucid automatically saves the current settings to the current AI profile when it closes. If you choose "Save as New," the settings at the time of closing are saved as a new AI profile.

<div class="centering_box">
    <img class="pic2" src="img/setting_profile.png">
    <img class="pic2" src="img/ai_profile_auto_save.png">
    <img class="pic2" src="img/ai_profile_auto_save_rename.png">
</div>



### Shortcut Key Settings

Egaroucid has shortcut keys assigned to frequently used functions, and this setting allows you to freely add and change them. You can freely assign shortcut keys to almost all functions of Egaroucid. Functions that are not displayed can be seen by scrolling. You can scroll with the mouse wheel, as well as the up and down buttons and the Page Up and Page Down buttons.

From version 7.8.2, a search box has been added, allowing you to filter shortcut setting items by function name. Since there are many items, it is useful to type part of the function name you want to set.

<div class="centering_box">
    <img class="pic2" src="img/shortcut_key_settings.png">
    <img class="pic2" src="img/shortcut_key_search.png">
</div>

If you want to delete (cancel) a shortcut key that has already been registered, press the delete button.

If you want to change/register a shortcut key, find the corresponding function, press the change button, and press the shortcut key you want to register on the spot. If there is no problem with the registration content, press the assign complete button or press the Enter key to complete the registration. In the image below, we are trying to assign Ctrl+Shift+N to the Game > New Self-Play function.

<div class="centering_box">
    <img class="pic2" src="img/shortcut_key_settings_2.png">
</div>

You cannot register a shortcut key that has already been registered for another function. In that case, the assign complete button cannot be pressed, and it will show which function it is registered for. In the image below, it is shown that the shortcut key A is already assigned to the Game > Analyze function.

<div class="centering_box">
    <img class="pic2" src="img/shortcut_key_settings_3.png">
</div>

You can combine Ctrl, Shift, and Alt with other keys, as in Ctrl+A or Ctrl+Shift+A. You cannot assign these modifiers on their own, or use Enter or Esc as shortcuts. On macOS, you can also use Command in a key combination.

For functions with shortcut keys set, the shortcut key is displayed in parentheses in the menu bar. For example, in the image below, the equal key is assigned as a shortcut to the shortcut key setting function, so (=) is displayed in the menu.

<div class="centering_box">
    <img class="pic2" src="img/shortcut_key_settings_4.png">
</div>

Since version 7.8.2, you can assign a shortcut to a saved AI profile and load it directly from the keyboard. You can also assign shortcuts to saved display profiles.

<div class="centering_box">
    <img class="pic2" src="img/ai_profile_shortcut_key.png">
</div>

The default keyboard shortcuts are listed below.

<ul>
    <li>Game Start Button Space</li>
    <li>Game
        <ul>
            <li><a href="#Game_New Game (Human vs. Human)">New Game (Human vs. Human)</a> Ctrl+N (New game)</li>
            <li><a href="#Game_Analyze">Analyze</a> A (Analyze)</li>
        </ul>
    </li>
    <li>Settings
        <ul>
            <li><a href="#Settings_AI Move Settings">AI makes a move for Black</a> B (Black)</li>
            <li><a href="#Settings_AI Move Settings">AI makes a move for White</a> W (White)</li>
        </ul>
    </li>
    <li>Display
        <ul>
            <li><a href="#Display_Display on Legal Moves > Disc Difference Evaluation">Display on Legal Moves > Disc Difference Evaluation</a> V (evaluation Value)</li>
            <li><a href="#Display_Display on Legal Moves > Umigame Number">Display on Legal Moves > Umigame Number</a> U (Umigame's number)</li>
            <li><a href="#Display_Display in Graph Area > Graph > Evaluation Value Graph">Evaluation Value Graph</a> D (estimated Disc difference)</li>
            <li><a href="#Display_Display in Graph Area > Graph > Cumulative Disc Loss Graph">Cumulative Disc Loss Graph</a> S (Sum of loss)</li>
            <li><a href="#Display_Laser Pointer">Laser Pointer</a> P (laser Pointer)</li>
        </ul>
    </li>
    <li>Operate
        <ul>
            <li><a href="#Operate_Make AI Play One Move">Make AI Play One Move</a> G (Go)</li>
            <li><a href="#Operate_Forward/Backward">Forward</a> →</li>
            <li><a href="#Operate_Forward/Backward">Backward</a> ←</li>
            <li><a href="#Operate_Forward/Backward">Return to First Position</a> Home</li>
            <li><a href="#Operate_Forward/Backward">Advance to Last Position</a> End</li>
            <li><a href="#Operate_Return to Randomly Generated Position">Return to Randomly Generated Position</a> Shift+Home</li>
            <li><a href="#Operate_Undo">Undo</a> BackSpace</li>
            <li><a href="#Operate_Save This Branch">Save This Branch</a> Ctrl+L (Line)</li>
            <li><a href="#Operate_Generate Random Position">Generate Random Board</a> Ctrl+R (Random)</li>
            <li><a href="#Operate_AI Operation > Stop/Resume Calculating">Stop Calculating</a> Q</li>
        </ul>
    </li>
    <li>Input/Output
        <ul>
            <li><a href="#Input/Output_Input > Input from Clipboard without Specifying Format">Input > Input any Format from Clipboard</a> Ctrl+V</li>
            <li><a href="#Input/Output_Input > Edit Board">Input > Edit Board</a> Ctrl+E (Edit board)</li>
            <li><a href="#Input/Output_Output > Copy Game Record up to Current Position">Output > Copy Transcript</a> Ctrl+C (Copy)</li>
            <li><a href="#Input/Output_Output > Copy Board as String">Output > Copy Board as String</a> Ctrl+Shift+C</li>
            <li><a href="#Input/Output_Output > Screenshot">Output > Screen Shot</a> Ctrl+S (Save / Screenshot)</li>
            <li><a href="#Input/Output_Output > Edit Board Image">Output > Edit Board Image</a> Ctrl+Shift+S</li>
        </ul>
    </li>
</ul>


If an update introduces a new default shortcut that you already assigned to another function, Egaroucid keeps your assignment.

On many screens, Enter activates a button such as "Import", "Start", or "OK". Esc takes you back to the previous screen.



### Shortcut Button Settings

Six buttons have been placed in the space at the upper right of the screen. You can freely assign functions to these buttons. This is useful when there are functions you want to use without opening the menu, or when you want to quickly use functions whose shortcut keys are difficult to remember.

You can assign AI profiles and display profiles to these buttons to switch quickly between settings for practice, analysis, and other tasks.

<div class="centering_box">
    <img class="pic2" src="img/custom_buttons.png">
    <img class="pic2" src="img/custom_button_setting1.png">
    <img class="pic2" src="img/custom_button_setting2.png">
    <img class="pic2" src="img/ai_profile_shortcut_button.png">
</div>



### Mouse Additional Button Settings

From version 7.8.1, it is now possible to assign shortcuts to mouse buttons as well as the keyboard. By using the side buttons of the mouse, you can perform operations such as moving forward/backward or having the AI play one move at hand.

Since version 7.8.2, you can assign AI profiles to extra mouse buttons. You can also assign display profiles.

<div class="centering_box">
    <img class="pic2" src="img/ai_profile_mouse_button.png">
</div>



## Display

These are the functions that can be accessed from here in the menu.

<div class="centering_box">
    <img class="pic2" src="img/display.png">
</div>

### Display Profile

You can save display-related settings as profiles and switch between them later. This is useful when you want to separate the information shown on the board or graph by purpose, such as practice, streaming, or analysis.

As with AI profiles, you can load profiles, save new profiles, edit names, and overwrite-save. You can also choose the automatic save method when Egaroucid closes: overwrite the current display profile or save the settings as a new display profile.

<div class="centering_box">
    <img class="pic2" src="img/display_profile.png">
    <img class="pic2" src="img/display_profile_auto_save.png">
</div>


### Display on Legal Moves > Legal Moves

You can set whether to display legal moves on the board. Legal moves are represented by small light blue dots.

<div class="centering_box">
    <img class="pic2" src="img/legal_moves.png">
</div>


### Display on Legal Moves > Disc Difference Evaluation

You can choose whether to display the evaluation value (final disc difference) on the legal move squares. It may also be referred to as hint display.

The evaluation value display can be turned on and off with the shortcut key V.

<div class="centering_box">
    <img class="pic2" src="img/hint.png">
</div>

#### Number of Displays

Also, if calculating the evaluation value for all legal moves is slow, you can select the number of displays. In the image below, 4 is selected, which means that the evaluation values of the top 4 moves are displayed.

If you display the evaluation value on the legal moves, the <a href="#How to Read the Screen_Graph">graph</a> will be automatically updated using that value.

#### Level

You can turn on/off the display of the level of the AI that is calculating the hints.

#### Display even on AI's turn

You can see the evaluation value during the AI's thinking even on the AI's turn. Turning this item on may increase the calculation time.

#### <span id="book-accuracy">Book Accuracy</span>

Displays the Book accuracy in 6 levels from A to F. It also displays the AI level at which the Book value was registered and the number of Book lines, which are internal information of the Book. For Book accuracy, A is the most reliable, and F is the most incomplete. For the registration level of the Book value, a larger value is more reliable. The larger the number of Book lines, the more reliable the Book value tends to be.

The number of lines in a certain position represents the number of positions registered in the book among the positions that can be reached by making a move from that position. When the number becomes large, it is displayed with K (1000 times) or M (1000000 times).

When learning the Book, I think it is good to prioritize learning unreliable moves.

Note that if this display is turned on, the word "book" will not be displayed on the squares due to space constraints.

<div class="centering_box">
    <img class="pic2" src="img/book_accuracy.png">
</div>
Book accuracy is determined by the state of the Book terminal when each player continues to make moves with a disc loss of less than 2. Please refer to the table below for details.

<div class="table_wrapper">
<table>
<tr>
<th>Accuracy</th>
<th>State</th>
<th>Judgment Criteria</th>
</tr>
<tr>
<td>A</td>
<td>The value is almost perfect</td>
<td>All terminals are perfect reads</td>
</tr>
<tr>
<td>B</td>
<td>High reliability</td>
<td>One or more terminals are perfect reads, and the other terminals are read to the end of the game</td>
</tr>
<tr>
<td>C</td>
<td>Accurate</td>
<td>All terminals are read to the end of the game</td>
</tr>
<tr>
<td>D</td>
<td>Reasonably accurate</td>
<td>One or more terminals are perfect reads, and there are other terminals that have not been read to the end</td>
</tr>
<tr>
<td>E</td>
<td>Fairly accurate</td>
<td>One or more terminals are read to the end of the game</td>
</tr>
<tr>
<td>F</td>
<td>The value is suspicious</td>
<td>There is no position read to the end of the game at the terminal</td>
</tr>
</table>
</div>
From Egaroucid 7.3.0 onwards, accuracy A is further evaluated in detail from AA to AF. AA to AF are judged by the state of the Book terminal when moves with a disc loss of 2 or less are continued.

#### Colored Hints

From version 7.8.0, we have prepared two color schemes for the hint numbers. In both color schemes, the best move is displayed in bold.

Default color scheme:

<div class="table_wrapper">
<table>
<tr>
<th>Value</th>
<th>Color</th>
</tr>
<tr>
<td>Best</td>
<td>Cyan</td>
</tr>
<tr>
<td>Other than best</td>
<td>White</td>
</tr>
</table>
</div>

Colored hints:

<div class="table_wrapper">
<table>
<tr>
<th>Accuracy</th>
<th>Value</th>
<th>Color</th>
</tr>
<tr>
<td>Book/Perfect Read</td>
<td>+</td>
<td>Cyan</td>
</tr>
<tr>
<td>Book/Perfect Read</td>
<td>0</td>
<td>White</td>
</tr>
<tr>
<td>Book/Perfect Read</td>
<td>-</td>
<td>Light Green</td>
</tr>
<tr>
<td>Mid-game Search/Probabilistic Endgame Search</td>
<td>+</td>
<td>Yellow</td>
</tr>
<tr>
<td>Mid-game Search/Probabilistic Endgame Search</td>
<td>0</td>
<td>Yellow</td>
</tr>
<tr>
<td>Mid-game Search/Probabilistic Endgame Search</td>
<td>-</td>
<td>Light Green</td>
</tr>
</table>
</div>

<div class="centering_box">
    <img class="pic2" src="img/default_color.png">
    <img class="pic2" src="img/colorful_color.png">
</div>

#### Simple Hint Display

To switch to simple mode, turn off Level, Book Accuracy, and the <a href="#Display_Display on Legal Moves > Umigame Number">Umigame number</a>. Each evaluation then appears in large type in the center of its square. A check mark in the upper right corner means the AI has calculated the exact result.

<div class="centering_box">
    <img class="pic2" src="img/hint_simple_mode.png">
    <img class="pic2" src="img/hint_simple_mode2.png">
</div>



### Display on Legal Moves > Umigame Number

For positions registered in the book, the Umigame number is calculated and displayed.

In the lower right of the square, the Umigame numbers for Black and White are displayed.

The Umigame number display can be turned on and off with the shortcut key U.

You can also set the depth to refer to the book when calculating the Umigame number. The default is 60 (refer as long as there is a book).

From version 7.8.2, you can set cumulative disc loss and score range as conditions for calculating Umigame numbers. If cumulative disc loss is set to 0, it becomes the normal Umigame number that follows only the locally best move at each position. Egaroucid counts the number of lines whose disc loss is within the cumulative disc loss and whose board score range stays within the setting, then displays the extended Umigame number. The settings are automatically applied after changes.

<div class="centering_box">
    <img class="pic2" src="img/umigame.png">
    <img class="pic2" src="img/umigame_condition_settings.png">
</div>


### Display on Legal Moves > Opening

When you hover the mouse over a square, it will show you the name of the opening.

The opening name is written in the <a href="#How to Read the Screen_Game Information">Game Information</a>, but that is "what opening has been played so far." On the other hand, what is displayed by this function is "what opening will it be if you play this move."

<div class="centering_box">
    <img class="pic2" src="img/opening_on_cell.png">
</div>


### Display on Legal Moves > Next Move

When you go back on the board, such as when reviewing a game, the move that was played immediately after is displayed faintly.

<div class="centering_box">
    <img class="pic2" src="img/next_move.png">
</div>
Note that if you select "Display on Legal Moves > Next Move > Change Display" here, you can change the display to a purple square.

<div class="centering_box">
    <img class="pic2" src="img/next_move_changed.png">
</div>


### Display on Discs > Last Move

You can display the last move made with a small red circle.

<div class="centering_box">
    <img class="pic2" src="img/last_move.png">
</div>

### Display on Discs > Flipped Discs (Previous)

This option highlights the discs flipped by the previous move. It also marks the last move with a red circle even when "Last Move" is off. This makes it easier to review a move or explain it to others.

<div class="centering_box">
    <img class="pic2" src="img/flipped_discs_previous.png">
</div>

### Display on Discs > Flipped Discs (Next)

Clearly displays the discs that will be flipped when a move is made on a hovered square.

<div class="centering_box">
    <img class="pic2" src="img/flipped_discs_next.png">
</div>

### Display on Discs > Stable Discs

A stable disc is a disc that cannot flip again, no matter how either player continues. Turn on "Display > On Disc > Stable" to mark stable discs with yellow dots.

<div class="centering_box">
    <img class="pic2" src="img/stable_discs.png">
</div>

Egaroucid starts with the same method it uses to identify stable discs during search. It may miss a stable disc, but every disc it marks is guaranteed to be stable. Since version 8.0.0, Egaroucid also checks continuations up to seven moves ahead to identify more stable discs.

With 11 or fewer empty squares, Egaroucid checks continuations to the end of the game. If this additional search finishes within 150 milliseconds, it identifies every stable disc. If time runs out, it marks only the discs it has already proved stable.



### Display on Discs > Move Order

Displays the order of moves as 1, 2, 3 from the first move. It is useful when you want to display the board and the game record together. There are two display methods: "board format" which displays the board after the move, and "game record format" which displays the turn of the move.

As an example, the F.A.T. draw is as follows.

<div class="centering_box">
    <img class="pic2" src="img/play_ordering.png">
    <img class="pic2" src="img/play_ordering2.png">
</div>



### Display in Information Area > Opening

<div class="centering_box">
    <img class="pic2" src="img/game_info.png">
</div>

You can display the name of the opening that led to the current position in the information area.



### Display in Information Area > Timer

Black and White each have a timer. With no time limit, each timer shows the time used. With a time limit, it shows the time remaining.

From version 7.8.2, you can manually start, pause, and reset the timer. On a human turn, the timer does not run until you press the start button. On an AI turn, if the timer has not yet been started even once, it starts automatically.

Choose "Display > On Info Area > Timer (min.)" to set a limit of 1 to 60 minutes in one-minute increments. Choose "N/A" at the far left for unlimited time. A player's timer flashes when time runs out.

The timers and their controls are hidden while <a href="#Display_AI's Focus">AI's Focus</a> is on.

<div class="centering_box">
    <img class="pic2" src="img/timer.png">
</div>



### Display in Information Area > Best Line

You can display the best line of play calculated by the AI in the information area. You can freely decide the length to display from 2 to 40 moves. Turning this setting on may increase the AI's calculation time.

<div class="centering_box">
    <img class="pic2" src="img/best_line.png">
</div>

### Laser Pointer

Makes the mouse cursor look like a laser pointer. This is useful when you want to make the mouse cursor stand out, such as during streaming.

<div class="centering_box">
    <img class="pic2" src="img/laser_pointer.png">
</div>


### Display in Graph Area

You can display information such as the AI's judgment of the situation as a graph.

The graph is automatically updated when the AI makes a move, <a href="#Display_Display on Legal Moves > Disc Difference Evaluation">when hints are displayed</a>, and <a href="#Game_Analyze">when the game is analyzed</a>.

There are two types of graphs that can be displayed.



### Display in Graph Area > Graph > Evaluation Value Graph

The evaluation value graph is a graph that displays the evaluation value calculated by the AI. When the graph goes up, Black is advantageous, and when it goes down, White is advantageous.

If you start over from the middle, it will be displayed as a branch with a black line.

<div class="centering_box">
    <img class="pic2" src="img/graph_value.png">
</div>


### Display in Graph Area > Graph > Cumulative Disc Loss Graph

The cumulative disc loss graph displays the cumulative value of disc loss (how far the played move is from the best move) from the first move for each of Black and White. The black line represents the cumulative disc loss for Black, and the white line represents the cumulative disc loss for White. If you start over from the middle, the branch will be displayed as a dark/light gray line.

The graph starts at 0 (the top) and gradually goes down. A place where the graph drops significantly is where a bad move was played. A position where the graph drops sharply can be seen as a difficult position for the player whose turn it is. Also, if the graph can be kept at the top for a long time, it means that good moves were played throughout the game.

<div class="centering_box">
    <img class="pic2" src="img/graph_loss.png">
</div>



### Show/Hide Graph

You can choose to show or hide the graph. If you hide it, the graph will be drawn with only light gray dots, as shown in the image. These dots are only at 0 and do not go up or down.

From version 7.8.2, positions created while generating random positions or XOT positions are no longer shown as values on the normal game graph. This makes it easier to focus on games and analysis starting from the generated position itself. If you turn on the "Display Random Position Graph" checkbox, the graph for the positions generated along the way for XOT and other random positions will also be displayed.

<div class="centering_box">
    <img class="pic2" src="img/graph_show.png">
    <img class="pic2" src="img/xot_graph_marker_loss.png">
</div>



### Display in Graph Area > Endgame Disc Loss

Displays the disc loss for each player over the last 20 moves of the endgame. You can choose 40 to 60 moves (default) or 41 to 60 moves as the endgame range.

<div class="centering_box">
    <img class="pic2" src="img/endgame_loss.png">
</div>



### 10-move prediction

Turn on "Display > 10-move prediction" to see how the board might look in ten moves if both sides play well. A black circle means the square will probably hold a black disc. A white circle predicts a white disc. For example, a white circle on a black disc means that disc is likely to be white in ten moves.

<div class="centering_box">
    <img class="pic2" src="img/endgame_prediction.png">
</div>

In this example, the white discs on d6 and g3 have black circles. Both are likely to be black in ten moves. The black circles along the right edge suggest that Black's wing will probably remain intact. Circles can also appear on empty squares.

Egaroucid examines up to 10,000 different sequences of ten moves, excluding passes. A circle appears when the same color occupies a square in at least 70% of the sequences examined. If a game ends before the tenth move, Egaroucid uses the final position. The circles may change as the search progresses.

The prediction uses the equivalent of level 1 play. It considers moves that lose at most four discs each, with a total loss of at most eight discs for both players combined over the ten moves.

You can save this setting in a <a href="#Display_Display Profile">display profile</a> or assign it to a keyboard shortcut, a shortcut button, or an extra mouse button.


### AI's Focus

A function that visualizes which disc is how advantageous for which player. When this function is turned on, some squares will be colored. Orange represents a disc that is advantageous for Black, and blue represents a disc that is advantageous for White. The darker the color, the greater the degree of advantage. Furthermore, when you hover the mouse over a legal move, the good places for that turn among the discs that will be flipped and not flipped by that move are enclosed in a blue square, and the bad places are enclosed in a red square. At that time, a solid square represents a disc that is actually flipped, and a dotted square represents a disc that is not actually flipped.

As an example, in the image below, the upper left is advantageous for Black. This is because White has played on the b2 square, and Black can aim for the upper left corner, and also because White cannot play on the top side. In contrast, the shape on the left side is advantageous for White. Also, in the image, when hovering over h3, the diagonal line is displayed with a red square. This means that if Black plays on h3, the diagonal line will be flipped, which is not good. In fact, due to the d7 disc that is flipped by h3, Black can no longer play on the bottom side. Also, by flipping the g4 and f5 discs, a good move of g5 is generated for White.

<div class="centering_box">
    <img class="pic2" src="img/local_strategy.png">
</div>



### Log

You can switch the log display on and off.

During the AI's calculation, the evaluation value appears in the log, so if you want to play seriously, we recommend hiding the log along with the graph.



### Change Color Tone

You can change the color tone of the graph. Please use this if the graph is difficult to see due to color vision characteristics.

The creator's intention was to make it easy to see for those with type 2 dichromacy and type 3 dichromacy. If you have any ideas about colors, please contact us.

<div class="centering_box">
    <img class="pic2" src="img/change_color.png">
</div>




## Operate

These are the functions that can be accessed from here in the menu.

<div class="centering_box">
    <img class="pic2" src="img/operate.png">
</div>


### Make AI Play One Move

You can have the AI play one move from the current position. G is assigned as a shortcut key.



### Forward/Backward

You can go back and forth between positions. If you can't go back/forward any further, nothing will happen.

Press the right arrow to go forward one move or the left arrow to go back one move. Home takes you to the first position and End to the last.

Furthermore, you can also go back and forth between positions by dragging the white vertical line displayed on the <a href="#How to Read the Screen_Graph">graph</a> to the left and right.



### Return to Randomly Generated Position

Press Shift+Home to return to the position you started from after using <a href="#Operate_Generate Random Position">Generate Random Board</a>. The same shortcut takes you back to the XOT starting position if you used <a href="#Operate_Generate XOT Position">Generate XOT Position</a>.



### Undo

You can go back to the previous position and at the same time undo the last move. You can use it when you want to "undo" during a game or when you want to change a move when arranging stones.

In addition, BackSpace is assigned as a shortcut key.



### Save This Branch

When you are arranging stones in the human vs. human game setting, if you go back to a position once and play a different move than last time, the evaluation value will be displayed on the graph with a black line (figure below). At this time, the black line is the branch side, and the white line is the main line.

The default shortcut is Ctrl+L.

<div class="centering_box">
    <img class="pic2" src="img/fork.png">
</div>

The moves on the branch side will be automatically erased if you go back to a position before the branch start position. However, if you press the "Save This Branch" button, you can make the moves on the branch side the main line and erase the moves that were the main line. The graph after saving the branch in the state of the above figure is the figure below.

<div class="centering_box">
    <img class="pic2" src="img/save_fork_graph.png">
</div>


### Generate Random Position

Automatically generates a random mid-game position. I implemented it for the purpose of studying Othello, such as generating a position without hints and judging the situation of that position.

Choose "Operate > Generate Random Board". Set "Moves" to the number of moves to play and "Score Range" to the range you want, then click "Generate". The example below asks for a position after 18 moves with a score of −38 to −21 for Black, equivalent to +21 to +38 for White. Egaroucid checks the score at the selected AI level, so the exact score may fall outside this range.

From version 7.8.1, it is now possible to narrow the width of the score range down to a minimum of 2 discs.

From version 7.8.2, graphs created while generating random positions are hidden by default. If you turn on "Display > Display in Graph Area > Graph > Display Random Position Graph," the graph during random position generation will also be displayed.

Ctrl+R is assigned as the default shortcut key for random position generation.

<div class="centering_box">
    <img class="pic2" src="img/generate_random_board.png">
</div>

#### How to Choose Moves

To make repeated large losses in the opening less likely, Egaroucid randomly sets a limit on how many discs a move may lose.

For all but the last two moves, Egaroucid chooses a move as follows.

Let $\mathrm{randdst}_{0,6}()$ be a random number drawn from a normal distribution with mean 0 and standard deviation 6. Round it to the nearest integer and take its absolute value to get the allowed loss $E$.

$E=\left|\mathrm{round}\left(\mathrm{randdst}_{0,6}()\right)\right|$

For example, a draw of $-3.7$ allows any move within four discs of the best move.

For the current position, let $A=\{(v,m)\}$ be the set of moves $m$ and their evaluations $v$ from the perspective of the player to move. Let $v_{\mathrm{max}}$ be the best evaluation.

$B=\left\{(v,m)\in A\middle|v\geq v_{\mathrm{max}}-E\right\}$

The set $B$ contains all moves that lose at most $E$ discs. Egaroucid chooses one of them at random.

At this stage Egaroucid uses the book value when available. Otherwise, it looks two moves ahead, as it does at level 1.

For each of the last two moves, Egaroucid chooses at random among moves whose resulting positions fall within the requested score range. It checks the penultimate move at level 15 or the level selected under <a href="#Settings_Level">Settings > Level</a>, whichever is lower. It checks the final move at the selected level.

If no penultimate move meets the target, Egaroucid uses the same random loss limit as for the earlier moves. If no final move meets the target, it starts over from the initial position. If all 40 attempts fail, your current game stays unchanged.



### Generate XOT Position

You can randomly generate an XOT starting position. It can be run from the menu "Operate > Generate XOT Position" and can also be assigned to shortcut keys, shortcut buttons, and mouse additional buttons.

XOT is a set of starting positions created and published by Matthias Berg, and Egaroucid includes it with the author's permission. Use this when you want to start practice games or analysis from an XOT position instead of the normal initial position. XOT fixes the first move to f5, but Egaroucid randomizes the first move as well from version 7.8.4 onward.

<div class="centering_box">
    <img class="pic2" src="img/xot_board_generation.png">
</div>



### Transform

You can transform the position symmetrically in the following 7 ways.

<ul>
    <li>Rotate 180 degrees</li>
    <li>Rotate 90 degrees clockwise</li>
    <li>Rotate 90 degrees counterclockwise</li>
    <li>Line symmetry with the black line</li>
    <li>Line symmetry with the white line</li>
    <li>Flip horizontally</li>
    <li>Flip vertically</li>
</ul>

The black line is the line from h1 to a8 (the line where the black discs are lined up in the initial position), and the white line is the line from a1 to h8 (the line where the white discs are lined up in the initial position).

<ul>
    <li>You can also input a game record, use the transform function to convert the first move to f5, and then <a href="#Input/Output_Output > Copy Game Record up to Current Position">copy the game record</a>.</li>
</ul>



### AI Operation > Stop/Resume Calculating

Click "Stop Calculating" or press Q to pause the AI. The information area shows "AI Paused", and the results calculated so far remain visible.

Pressing the "Resume Calculating" button resumes calculation. Hints, best lines, AI focus, Umigame numbers, Book accuracy, game analysis, AI move calculations, and other calculations interrupted while stopped are recalculated as needed after resuming.

This also pauses the <a href="#Display_10-move prediction">10-move prediction</a>. If you resume without changing the position, the prediction continues from where it left off.

<div class="centering_box">
    <img class="pic2" src="img/ai_calculation_stopped.png">
</div>



### AI Operation > Clear Cache

The AI automatically saves the evaluation values of some positions during search to speed up subsequent searches. This erases all saved positions.

<ul>
    <li>This function is related to the <a href="#Settings_Hash Level">Hash Level</a> setting.</li>
</ul>




## Input/Output

Open the "In/Out" menu to access the Game Library and the input and output commands.

<div class="centering_box">
    <img class="pic2" src="img/in_out.png">
</div>

### Game Library

The Game Library lists the games in the <code>Egaroucid/games</code> folder under Documents.

Open "In/Out > Game Library" to see the date, players, result, and memo for each <a href="#Input/Output_Output > Save Game">saved game</a>. Double-click a game to load it. The next time you open the library, it returns to the last folder you viewed.

Long player names and memos may be shortened in the list. The winner's name has a red background and the loser's a blue background. A draw appears in orange. Unfinished games show <code>??-??</code> and have no background color behind the names.

Use the mouse wheel, arrow keys, Page Up, or Page Down to scroll. Click the pencil to edit game information or rename a folder. You can select multiple items and drag them between folders. Before deleting a folder, move or delete everything inside it.

In version 7.8.2, game library operations were reorganized to feel more like Explorer. You can deselect by clicking an empty area, select all with Ctrl+A, and copy, cut, and paste with Ctrl+C/Ctrl+X/Ctrl+V. Also, if you enable the recycle bin, deleted games are first moved to the recycle bin and can then be permanently deleted inside it.

<div class="centering_box">
    <img class="pic2" src="img/game_library_root.png">
    <img class="pic2" src="img/game_library_recycle_bin.png">
</div>


### Input > Input from Clipboard without Specifying Format

Copy the text to the clipboard, then press Ctrl+V or choose "Input > Input any Format from Clipboard" to load it directly on the main screen. To add moves to the current position, use <a href="#Input/Output_Input > Input text without specifying format">Input Text with any format</a> instead.

Egaroucid supports five types of text format input: game record, board format, GGF (Generic Game Format), Othello Quest format, and a general-purpose board + game record format. Egaroucid automatically determines these formats. Please refer to the following for each supported format.



### Input > Input text without specifying format

This function is for writing game information in a text box and having Egaroucid read it. The input format is automatically determined by Egaroucid. As shortcut keys for each button, you can perform the "Import" operation with Enter and the "Back" operation with Esc.

<div class="centering_box">
    <img class="pic2" src="img/input_text.png">
</div>

Egaroucid supports five types of text format input: game record, board format, GGF (Generic Game Format), Othello Quest format, and a general-purpose board + game record format. Egaroucid automatically determines these formats. The details of each format are as follows.

<b>Game Record Format</b> uses move coordinates such as <code>f5D6</code>. Egaroucid ignores spaces and letter case. You can omit passes or write <code>PA</code> or <code>PS</code> in either case. A pass is valid only when the player has no legal move.

If the sequence is legal from the initial position, Egaroucid starts there. If it is legal only from the current position, Egaroucid appends the moves to that position and keeps the player names and memo. If you are exploring a branch, it adds the moves to that branch and leaves the main line intact.

Example of game record format: <code>f5d6c3d3c4</code>

<b>Board Format</b> lists the squares in order from a1, b1, c1 through h8. Use "." or "-" for an empty square, "X", "x", "B", "b", "0", or "*" for Black, and "O", "o", "W", "w", or "1" for White. You can mix symbols and include spaces and line breaks. Append one more symbol for the player to move. The example below shows the Tiger opening (f5d6c3d3c4).

Example of board format: <code>------------------XO------XXX------OXX-----O-------------------- O</code>

<b>GGF (Generic Game Format)</b> supports Othello and other games. Egaroucid automatically reads the names of the players from the PB (Black) and PW (White) fields.

Example of GGF: <code>(;GM[Othello]PC[]PB[b_player]PW[w_player]RE[-32]TI[0]TY[8]BO[8  ---------------------------O*------*O---------------------------  *]B[E6]W[F6]B[F5]W[D6]B[C3]W[G4]B[C6]W[F4]B[H4]W[F3]B[G5]W[E3]B[D3]W[C4]B[C5]W[G6]B[H6]W[H3]B[G3]W[E2]B[E1]W[D7]B[D8]W[B3]B[B5]W[F7]B[F8]W[D2]B[D1]W[C7]B[A3]W[H5]B[H2]W[C8]B[F2]W[E8]B[B8]W[E7]B[B4]W[A4]B[A6]W[A5]B[B6]W[H7]B[H8]W[G8]B[G7]W[A8]B[PA]W[A7]B[PA]W[B7]B[PA]W[A2]B[B2]W[G2]B[F1]W[H1]B[PA]W[A1]B[C2]W[G1]B[B1]W[C1];)</code>

<b>Othello Quest Format</b>: The save format used as internal data in Othello Quest. Egaroucid also automatically reads player data.

Example of Othello Quest format: <code>{"name":"player","args":[{"attrs":["opp:human","opp:strong","opening:vs-DiagonalOpening"],"id":"id","gtype":"reversi1","players":[{"id":"b_player_id","name":"b_player","oldR":1500.0,"newR":1500.0,"oldD":0,"newD":0},{"id":"w_player_id","name":"w_player","oldR":1500.0,"newR":1500.0,"oldD":1,"newD":1}],"position":{"moves":[{"t":1,"m":"e6"},{"t":218,"m":"f6"},{"t":639,"m":"f5"},{"t":467,"m":"d6"},{"t":685,"m":"c3"},{"t":884,"m":"g4"},{"t":687,"m":"c6"},{"t":705,"m":"f4"},{"t":1265,"m":"h4"},{"t":1013,"m":"f3"},{"t":2397,"m":"g5"}]},"tcb":60000,"created":"2024-12-24T00:00:00.000Z","finished":false}]}</code>

<b>General-purpose board + game record format</b>: A format consisting of board information (optional) and game record information. It supports the formats of various software. The game record part automatically ignores extra character strings, so it can be read even if character strings such as "1." are mixed in.

Example of board + game record: <code>---------------------------OX------OXX-----O-------------------- X c3d3c4f4f6f3</code>

For example, you can also input the game record that can be copied in PlayOK: <code>F5 f4 2. F3 g4 3. H3 f6 4. G5 g6 5. E6 h6 6. H5 e7 7. E3 d2 8. F7 f8 9. E2 c5 10. B5 d6 11. C4 c3 12. D7 b3 13. C6 b6 14. D3 c7 15. D8 c8 16. E8 b4 17. C1 c2 18. G3 b7</code>



### Input > Input from Othello Quest

You can search for and import public Othello Quest games by user name. Enter a user name, choose the game mode from 5 minutes, 1 minute, or XOT, and search.

The results show the date, players, and outcome of each game. Double-click a game to load it on the board. To save selected games, click "Save to Game Library" and choose a folder. Egaroucid remembers the last user name and game mode you searched for.

<div class="centering_box">
    <img class="pic2" src="img/othello_quest_menu.png">
    <img class="pic2" src="img/othello_quest_search.png">
    <img class="pic2" src="img/othello_quest_results.png">
    <img class="pic2" src="img/othello_quest_save_to_library.png">
</div>



### Input > Edit Board

Under "Color" on the right, select Black, White, or Empty. Click a square on the board to place or remove a disc. When you finish, click "Import as Black's Turn" or "Import as White's Turn" according to who moves next.

Press B for Black, W for White, or E for Empty. Enter imports the position with Black to move if the total disc count is even and White to move if it is odd. If a pass or another event has changed the turn, click the appropriate import button instead. Press Esc to go back.

From version 7.8.2, you can use the "Update following positions" option. When you go back to a position and edit the board, turning this option on before importing applies the edit not only to the current position but also to the following positions. This is useful when you want to correct an earlier input mistake from the middle of the game record.

<div class="centering_box">
    <img class="pic2" src="img/edit_board.png">
    <img class="pic2" src="img/edit_board_following_positions.png">
</div>


### Input > Input Bitboard

This is a function for Othello AI developers.

Egaroucid uses a bitboard (two 64-bit unsigned integers) to represent the board internally. You can manually input this information as is.

Please input each of the turn side and the opponent side as a hexadecimal number and select whether it is black's turn or white's turn. In the figure below, the tiger opening is input.

You don't have to add "0x". Also, you can omit the leading zeros if they continue. Both uppercase and lowercase alphabets are supported.

You can switch the input area with the Tab key.

This is a function corresponding to <a href="#Input/Output_Output > Output Bitboard">Output Bitboard</a>.

In Egaroucid, the least significant bit is h8, and the most significant bit is a1. If you want to reverse it, please <a href="#Operate_Transform">rotate the board 180 degrees</a> after importing.

<div class="centering_box">
    <img class="pic2" src="img/import_bitboard.png">
</div>


### Output > Copy Game Record up to Current Position

You can easily copy the game record up to the position displayed in the <a href="#How to Read the Screen_Board">board area</a>.

To load the copied moves, use the game record format in <a href="#Input/Output_Input > Input text without specifying format">Input Text with any format</a>.

Ctrl+C is assigned as a shortcut.

You can copy a game record in this format.

<code>f5d6c3d3c4f4f6f3e6e7d7g6f8f7g5h6h4g4h3h5h7</code>



### Output > Copy Board as String

Press Ctrl+Shift+C to copy the position in the <a href="#How to Read the Screen_Board">board area</a> as a string.

To load the copied position, use the board format in <a href="#Input/Output_Input > Input text without specifying format">Input Text with any format</a>.

You can copy board information in this format.

<code>------------------XO-O-X--XXOOOX---XXXOX---XXXXX---XXO-X-----X-- O</code>



### Output > Screenshot

"Screen Shot" saves the board as a PNG and copies the image to the clipboard. On Windows, it also copies the file so you can paste it into a folder in File Explorer. The filename contains the date, time, and game record. The default folder is <code>Egaroucid/screenshots</code> under Documents. To choose another folder, open "Output > Screen Shot > Change Saving Place".

The resolution of the image depends on the size of the Egaroucid screen. If you want a high-resolution image, please maximize the screen before taking a screenshot.

<div class="centering_box">
    <img class="pic2" src="img/screen_shot.png">
</div>
<ul>
    <li>This function is positioned as a simplified version of <a href="#Input/Output_Output > Edit Board Image">Edit Board Image</a> with an evaluation value display.</li>
</ul>


### Output > Edit Board Image

Press Ctrl+Shift+S to open "Edit Board Image". You can mark up the board and save a diagram for a lesson, booklet, or game commentary.

Select a mark from the palette on the right, then click a disc or square to draw it. Squares, stars, and circles are available in black, white, or outline styles. A disc-flip symbol is also available. To remove a mark, select the same type and click its square again.

To draw an arrow, select the arrow in the palette, then click the starting square followed by the ending square. After selecting the start, move the mouse to preview the arrow. Both ends snap to the centers of the squares.

Select the eraser icon and click a square to remove its mark. To remove an arrow, click its line. "Clear all" removes all marks, evaluation values, and arrows from the current position.

Select "Value" and click a legal move to display its evaluation. The calculation uses the AI level selected under "Settings > Level".

You cannot change the placement of stones on this screen, so please create the stone placement by <a href="#Input/Output_Input > Input text without specifying format">inputting a game record</a> or <a href="#Input/Output_Input > Edit Board">editing the board</a> before using this function.

Use "Coordinates" to include or exclude coordinates. Set "Color" to "Monochrome" for black-and-white printing. For color images, "Outer Frame" lets you choose white or dark gray.

Under "File Format", choose PNG, SVG, EPS, or PDF. The default is PNG.

Egaroucid remembers the selected mark, coordinate visibility, color mode, outer frame color, and file format, even after you restart the application.

Marks and arrows are retained for each position in the currently open game. After choosing "Back" or visiting another position, you can return to the same position's editor and continue editing. They are cleared when you start a new game, load another game, or close Egaroucid. Use "Save" to keep a diagram as an image.

Click "Save" to save the diagram in the selected format. The filename contains the date, time, and game record. The default folder is <code>Egaroucid/screenshots</code> under Documents. To change it, choose "Output > Screen Shot > Change Saving Place".

On Windows, Egaroucid copies the saved file to the clipboard for all four formats. For PNG, it also copies the image itself so you can paste it directly into an image editor. On other platforms, only PNG image data goes to the clipboard.

I assigned Esc as a shortcut key for "Back".

PNG resolution depends on the size of the Egaroucid window. Maximize the window before saving for a higher-resolution PNG. SVG, EPS, and PDF are vector formats that scale independently of the window size, making them suitable for enlargement and printing.

<div class="centering_box">
    <img class="pic2" src="img/edit_board_image.png">
    <img class="pic2" src="img/edit_board_image_monochrome.png">
    <img class="pic2" src="img/edit_board_image_shot_color.png">
    <img class="pic2" src="img/edit_board_image_shot_monochrome.png">
</div>


### Output > Save Game

Saves the game in Egaroucid's original format. The final result, graph information, and elapsed time since the start of the game are also automatically saved.

Enter the names of the players and a memo, then click "Save main line" to choose a destination folder. Even if you have stepped back to an earlier position, Egaroucid saves the entire main line.

To save the branch you are exploring as the main line, first choose <a href="#Operate_Save This Branch">Operate > Save this Branch</a>. This replaces the rest of the original main line. If you want to keep both, save the original main line before switching.

You can copy and paste with Ctrl+V. As shortcut keys, you can switch the input area with the Tab key and perform the "Back" operation with Esc. Cursor movement is supported from version 6.5.2. There is a limit of 10,000 characters for memo input.

From version 7.7.0, you can now create folders arbitrarily. Select the save destination folder and press the "Save Here" button. You can move folders by double-clicking. You can also move folders and game information to any folder by drag and drop.

From version 7.8.2, selecting a save destination and organizing games after saving are handled with the same mechanism as the <a href="#Input/Output_Game Library">Game Library</a>. Games imported from Othello Quest can also be saved to the same library.

To load a saved game, double-click it in <a href="#Input/Output_Game Library">In/Out > Game Library</a>.

The data is saved in the Egaroucid/games folder in the Documents folder.

<div class="centering_box">
    <img class="pic2" src="img/output_game.png">
    <img class="pic2" src="img/output_game_new_folder.png">
</div>



### Output > Output Bitboard

This is a function for Othello AI developers.

Egaroucid uses a bitboard (two 64-bit unsigned integers) to represent the board internally. You can output this information as is.

Two 64-bit unsigned integers are copied as hexadecimal numbers separated by tabs. You can copy in two ways.

<ul>
    <li>Turn/Opponent: The disc placement of the turn side and the disc placement of the opponent side</li>
    <li>Black/White: The disc placement of the black discs and the disc placement of the white discs</li>
</ul>

As an example, for the tiger opening (<code>f5d6c3d3c4</code>, white's turn), the following character string is copied.

Turn/Opponent: <code>0x0000100010100000	0x000020380c000000</code>

Black/White: <code>0x000020380c000000	0x0000100010100000</code>

In Egaroucid, the least significant bit is h8, and the most significant bit is a1.

This is a function corresponding to <a href="#Input/Output_Input > Input Bitboard">Input Bitboard</a>.




## Book

This is a function for advanced users. For Book-related functions, I have written <a href="./book">here</a> about usage examples and format details, so please read it together. You can access it from here in the menu.

<div class="centering_box">
    <img class="pic2" src="img/book.png">
</div>


### Book Operation Settings

Egaroucid has functions to automatically operate the book (automatic learning, automatic reduction, etc.). In Egaroucid, the operation is set with four items: depth, error per move, accumulated error, and leaf error.

Depth $D$ simply represents the depth of the book. It operates on positions up to a maximum of $D$ moves from the first move.

Error per move $E_1$ means that it searches up to $E_1$ disc loss from the best move in that position.

Accumulated error $E_{\mathrm{sum}}$ means that it only searches for moves where the disc loss is $E_{\mathrm{sum}}$ or less, adding up the disc loss from the position where the book learning started.

Leaf error $E_{\mathrm{leaf}}$ means that it only searches for leaves that have a disc loss of $E_{\mathrm{leaf}}$ or less with respect to the value of the position already registered in the book.

Note that this setting has a checkbox. If you uncheck it, that item will be calculated as unlimited (displayed as Inf).

<div class="centering_box">
    <img class="pic2" src="img/book_settings.png">
</div>


### Book Operation > Edit with Right Click

You can manually correct the book value or add a position to the book by right-clicking a legal move, typing in a number (ten-key is also supported), and pressing Enter.

Right-clicking a legal move enters book manual editing mode. You can exit this mode by right-clicking the same square again or pressing the Esc key. If you manually input a value, the level at which the book value was calculated is recorded as "S", which is higher than all AI settings.

The edited book is automatically saved when Egaroucid is closed. The default save location is Egaroucid/book.egbk3 in the Documents folder.

<div class="centering_box">
    <img class="pic2" src="img/fix_book_by_right_click.png">
</div>


### Book Operation > Book Learning

This is the automatic book learning button.

Create the starting position where you want to start learning, check the AI level to use and the book learning settings, and then press this button to go to the confirmation screen. If the starting position is not a position registered in the book, it will automatically register the book up to the starting position using the value last registered in the book in the game record leading to the starting position.

Press "Start" here to start learning. After a while, "Completed" will appear, and you can go back.

In addition, if you want to force quit during learning, a "Stop Learning" button will appear, so please press it. To prevent unforeseen accidents during learning, the X button in the upper right corner of the window is disabled.

The edited book is automatically saved when Egaroucid is closed. The default save location is Egaroucid/book.egbk3 in the Documents folder.

<div class="centering_box">
    <img class="pic2" src="img/book_deviate.png">
</div>

This function became almost exactly the same implementation as Edax's Book deviate in version 7.3.0. Before that, it was implemented to have more registered positions than Edax.

The book has a concept called a leaf, which means "this is the best-looking move among the moves not registered in the book." The book learning function of Egaroucid is implemented by repeating the work of registering this leaf in the book as long as the conditions are met. Therefore, if the evaluation value and move of the leaf are too absurd, learning will not go well. In such a case, please try the leaf recalculation function.



### Book Operation > Book Learning with Specified Game Record

This function was added in version 7.1.0. In the Book learning above, you had to set the starting position for learning yourself, but with this function, you can set multiple starting positions for learning as a game record and learn them in order. If the starting position is not a position registered in the book, it will automatically register the book up to the starting position using the value last registered in the book in the game record leading to the starting position.

Please input the game record separated by newlines as shown in the figure below. At this time, there is a limit of 10,000 characters for the entire text. You can also create a separate text file with the game records listed separated by newlines and drag and drop it. In this case, there is no character limit. When inputting a large amount of game records, we recommend preparing an external text file from the viewpoint of character limit and ease of dealing with errors when they occur.

Pressing the start button will start learning. At this time, if you press the "Start" button in the middle, normal book learning will start, but if you press the "Start with specified number of loops" on the right, learning will be performed for the specified number of loops. This number of loops is an index of how many times the book learning process is performed. If nothing is specified (in normal learning), it will be infinite, but by specifying it, you can shorten the learning time. However, there is a possibility that the number of mistakes in the book will increase. I feel that 15 is usually good, so I added this option.

When you press the start button, it first checks for mistakes in the game record, and an error will be issued if there is a mistake. The line where the error occurred will be displayed, so press the back button and correct the game record.

<div class="centering_box">
    <img class="pic2" src="img/book_deviate_with_transcript.png">
    <img class="pic2" src="img/book_deviate_with_transcript_error.png">
    <img class="pic2" src="img/book_deviate_with_transcript_training.png">
</div>


### Book Operation > Add Current Game Record to Book

Adds the game record up to the current position to the Book up to the specified depth. At that time, the best move is also additionally registered for each position. This is a function similar to Book Store in Edax.



### Book Operation > Fix Book

This command rebuilds the links between positions in the book, works backward from the leaves to calculate book values using negamax, and removes positions unreachable from the initial position. It also updates the <a href="#book-accuracy">line counts</a>.

The corrected book is automatically saved when Egaroucid is closed.

The default save location is Egaroucid/book.egbk3 in the Documents folder.

From version 7.8.2, "Fix Book (Edax-compliant)" has returned. Separate from the normal Fix Book, it fixes Book values while also treating Edax-format leaves as candidates. Use this when you place importance on exchanging Books with the Edax format. However, perfect compatibility is not guaranteed.



### Book Operation > Reduce Book

According to the items set in the <a href="#Book_Book Operation Settings">book settings</a>, for the positions ahead of the specified position, if a move is too bad or if a position beyond the set depth is registered in the book, the registration is canceled.

The corrected book is automatically saved when Egaroucid is closed.

The default save location is Egaroucid/book.egbk3 in the Documents folder.



### Book Operation > Recalculate Leaves

As I wrote a little in <a href="#Book_Book Operation > Book Learning">book learning</a>, the concept of a leaf, which is held as internal information of the book, is very important in the book learning function. Depending on the book (especially when importing past egbk2 or egbk formats), the calculation of the leaves may not be going well. In such a case, you can use this function to calculate the evaluation value and move of the leaf with high accuracy.

In this function, the AI level that can be set in <a href="#Settings_Level">Settings>Level</a> and each item that can be set in the <a href="#Book_Book Operation Settings">book settings</a> item are used.

Similar to automatic book learning, it generates a position registered in the book that satisfies the conditions of error per move and total error of the move sequence, and calculates the leaf of that position at the set AI level.

Increasing the level or increasing the allowable error will greatly increase the calculation time.

<div class="centering_box">
    <img class="pic2" src="img/recalculate_leaves.png">
</div>


### Book Operation > Recalculate Line Numbers

This command recalculates the number of lines in the book for each position. Turn on <a href="#book-accuracy">Book Accuracy</a> to see the updated values.



### File Operation > Load Book

You can load Books in various formats. The supported formats are Egaroucid format (```.egbk3```, ```.egbk2```, ```.egbk```) and Edax format (```.dat```). If the extension is not one of these, the load button cannot be pressed.

The loaded Book is converted to ```.egbk3``` format internally. For ```.egbk``` format, you need to manually set the AI level when loading due to compatibility issues.

<div class="centering_box">
    <img class="pic2" src="img/book_import1.png">
    <img class="pic2" src="img/book_import2.png">
</div>
In version 7.8.0, some of the processing when loading an Edax format Book was changed.



### File Operation > Export Book

You can export the currently used Book to a file in Egaroucid format or Edax format. Note that Egaroucid automatically saves the Book when it is changed upon exit, but this is a separate function to export the Book to an arbitrary location.

As internal information of the Book, it contains information for each position about what level of AI was used to search that position. Pressing the "Export" button will export at the level currently held in the app, but pressing "Export at specified level" will export at the level set in the lower bar. Pressing the Enter key has the same behavior as pressing the "Export" button.

Please enter the path with the extension ```.egbk3``` for Egaroucid format and ```.dat``` for Edax format. It is designed so that it cannot be exported with any other extension.

Conversion to Edax format does not guarantee perfect compatibility. In addition, we are not responsible for any problems caused by conversion to Edax format.

From version 7.8.2, a "Force Stop" button is displayed while exporting a Book. Even if you stop partway through, it exports through a temporary file so that the existing destination Book file is not corrupted. If you close the window during Book export, Egaroucid requests that export stop before exiting.

When exporting in Edax format, you can choose "with additional calculation" or "without additional calculation." "With additional calculation" recalculates the leaves needed to make the Book valid as Edax format before exporting. "Without additional calculation" uses only the position information already present in the internal Egaroucid Book and converts it to Edax format without search or additional calculation.

Also, if you choose Edax format with additional calculation, you can specify the leaf level. The leaf level is the AI level used when recalculating leaves that became necessary for Edax format.

<div class="centering_box">
    <img class="pic2" src="img/book_export_1.png">
    <img class="pic2" src="img/book_export_edax_leaf_level.png">
    <img class="pic2" src="img/book_export_3.png">
</div>

Since version 7.8.0, some of the processing when exporting an Edax format Book has changed.



### File Operation > Merge Book

You can merge two books. For the book you want to merge, please enter the path or drag and drop it.

The new book is merged with the book loaded at Egaroucid startup, and if there is a conflict, it is overwritten with the one with the higher AI level that calculated the Book value. If the levels are the same, it is overwritten with the new one.

You can also use Egaroucid format books (```.egbk3```) and Edax format books (```.dat```). For older Egaroucid format books, please use the Book loading function to convert them to ```.egbk3``` format before using this function.

Conversion from Edax format does not guarantee perfect compatibility. In addition, we are not responsible for any problems caused by conversion from Edax format.



### File Operation > Reference Book

You can change the book to be loaded at startup. Please enter the path or drag and drop it.

The default is Egaroucid/book.egbk3 in the Documents folder.



### Book Information

Displays information about the positions registered in the Book. The left half displays the number of registered positions for each AI level, and the right half displays the number of registered positions for each number of moves played. This function is a simple implementation, so it is a little difficult to see.

<div class="centering_box">
    <img class="pic2" src="img/book_information.png">
</div>




## Help

### How to use

This is a button that takes you to this page.



### Website

This is a button that takes you to the top page of the Egaroucid official website.



### Bug Report

This is a button that takes you to a Google Form where you can report bugs and request new features.



### Check for Updates

Checks if a new version is available. If there is a new version, you can open the download page by pressing the download button.



### Automatic Update Check

You can choose whether to automatically check for updates when Egaroucid is started. Egaroucid is developed with the highest possible compatibility with past versions, and various bugs are fixed in the latest version, so we always recommend updating to the latest version.



### Data Migration

Use this function to move Egaroucid settings, saved games, books, and other data to another PC. Export the data on the source PC, then import the resulting migration folder on the destination PC.

#### Export data on the source PC

Choose "Export Data" and select a save location. A migration folder named Egaroucid_Settings_date-and-time is created there, containing settings, saved games, books, and other data. Copy this folder to the destination PC using a USB drive or another method.

#### Import data on the destination PC

On the destination PC, choose "Import Data" and select the Egaroucid_Settings_... folder you copied. Settings, games, books, and other data are copied from this folder into the locations used by Egaroucid on the destination PC.

Files with the same names on the destination PC are overwritten with the contents of the migration folder. Games and books that are not in the migration folder remain on the destination PC. For example, if the migration folder contains only game A and the destination PC has games A and B, A is overwritten and B is kept.

Importing does not change the contents of the migration folder. The imported book is ready to use without restarting Egaroucid.

<div class="centering_box">
    <img class="pic2" src="img/data_migration_menu.png">
    <img class="pic2" src="img/data_migration_export.png">
    <img class="pic2" src="img/data_migration_import.png">
</div>



### License

You can display the license of Egaroucid and the licenses of the libraries used in Egaroucid together.




## Language

You can change the language. It supports Japanese, English, and Chinese (Simplified and Traditional (Taiwan)). Chinese (both Simplified and Traditional) is a user translation.
By creating a language pack with a json file, it should be possible to support other languages (as long as the font supports it...). The language pack is language_name.json in resources/languages in the Egaroucid installation folder. If you add a language pack here, write the English name of the language and the display name of the language in languages.json, and create an image of the language name to be displayed, it will be reflected in Egaroucid.
If you translate it yourself, please contact us and we will officially adopt that translation. Please do not hesitate to contact us.

<div class="centering_box">
    <img class="pic2" src="img/language.png">
</div>
