/* Egaroucid for Web, GPL-3.0-or-later */
let engineReady = false;

function fatal(error) {
    engineReady = false;
    self.postMessage({ type: 'fatal', error: String(error && error.message || error) });
}

var Module = {
    noInitialRun: true,
    locateFile: function(path) {
        return path === 'ai.wasm' ? 'ai.wasm?v=671-64m' : path;
    },
    print: function() {},
    printErr: function() {},
    onAbort: fatal,
    onRuntimeInitialized: function() {
        let pointer = 0;
        try {
            pointer = _malloc(4);
            if (!pointer || _init_ai(pointer) !== 0) throw new Error('AI initialization failed');
            engineReady = true;
            self.postMessage({ type: 'ready' });
        } catch (error) {
            fatal(error);
        } finally {
            if (pointer) _free(pointer);
        }
    }
};

function legalMoves(board, player) {
    const moves = [];
    for (let cell = 0; cell < 64; ++cell) {
        if (board[cell] !== -1) continue;
        for (const [dy, dx] of [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]]) {
            let y = (cell >> 3) + dy, x = (cell & 7) + dx, count = 0;
            while (y >= 0 && y < 8 && x >= 0 && x < 8 && board[y * 8 + x] === 1 - player) {
                ++count; y += dy; x += dx;
            }
            if (count && y >= 0 && y < 8 && x >= 0 && x < 8 && board[y * 8 + x] === player) {
                moves.push(cell);
                break;
            }
        }
    }
    return moves;
}

self.onmessage = function(event) {
    const { id, type, board, level, player } = event.data;
    let boardPointer = 0, valuesPointer = 0;
    try {
        if (!engineReady) throw new Error('AI is not ready');
        if (!Array.isArray(board) || board.length !== 64 || board.some(v => v !== -1 && v !== 0 && v !== 1) ||
            (player !== 0 && player !== 1) || !Number.isInteger(level) || level < 0 || level > 15 ||
            (type !== 'move' && type !== 'hint')) throw new Error('Invalid AI request');
        const legal = legalMoves(board, player);
        // The C++ entry point otherwise searches for the opponent after a pass.
        if (!legal.length) {
            self.postMessage({ id: id, move: -1, value: null, values: Array(64).fill(-1) });
            return;
        }
        boardPointer = _malloc(64 * 4);
        if (!boardPointer) throw new Error('AI board allocation failed');
        HEAP32.set(board, boardPointer / 4);
        if (type === 'move') {
            const packed = _ai_js(boardPointer, level, player);
            const move = Math.floor(packed / 1000);
            if (!legal.includes(move)) throw new Error('AI returned an illegal move');
            self.postMessage({ id: id, move: move, value: packed - move * 1000 - 100 });
        } else {
            valuesPointer = _malloc(74 * 4);
            if (!valuesPointer) throw new Error('AI hint allocation failed');
            _calc_value(boardPointer, valuesPointer, level, 1 - player);
            // Read the current heap and copy before freeing or sending it.
            const values = Array.from(HEAP32.subarray(valuesPointer / 4 + 10, valuesPointer / 4 + 74));
            self.postMessage({ id: id, values: values });
        }
    } catch (error) {
        self.postMessage({ id: id, error: String(error && error.message || error) });
    } finally {
        if (valuesPointer) _free(valuesPointer);
        if (boardPointer) _free(boardPointer);
    }
};

try {
    importScripts('ai.js?v=671-64m');
} catch (error) {
    fatal(error);
}
