// Run with: node --test web_resources/test_web_worker.cjs
const { test, before } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.join(__dirname, 'ja/web');

function client() {
    const workers = [];
    class Worker {
        constructor() { this.sent = []; workers.push(this); }
        postMessage(data) { this.sent.push(data); }
        terminate() { this.terminated = true; }
        emit(data) { this.onmessage({ data }); }
    }
    const context = vm.createContext({ Worker, DOMException });
    vm.runInContext(fs.readFileSync(path.join(root, 'engine.js'), 'utf8'), context);
    return { api: context.Egaroucid, workers };
}

test('requests wait for initialization and capture the submitted board', async () => {
    const { api, workers } = client();
    const board = Array(64).fill(-1);
    const response = api.request('move', board, 1, 0);
    board[0] = 1;
    assert.equal(workers[0].sent.length, 0);
    workers[0].emit({ type: 'ready' });
    await api.ready;
    assert.equal(workers[0].sent[0].board[0], -1);
    workers[0].emit({ id: workers[0].sent[0].id, move: 19, value: 0 });
    assert.equal((await response).move, 19);
});

test('reset rejects active work, terminates the worker and ignores its late reply', async () => {
    const { api, workers } = client();
    workers[0].emit({ type: 'ready' });
    await api.ready;
    const old = api.request('move', Array(64).fill(-1), 15, 0);
    const rejected = assert.rejects(old, { name: 'AbortError' });
    await Promise.resolve();
    assert.equal(api.cancel(), true);
    await rejected;
    assert.equal(workers[0].terminated, true);
    const next = api.request('hint', Array(64).fill(-1), 2, 1);
    workers[0].emit({ type: 'fatal', error: 'late old worker error' });
    workers[0].emit({ id: workers[0].sent[0].id, move: 0 });
    workers[1].emit({ type: 'ready' });
    await api.ready;
    workers[1].emit({ id: workers[1].sent[0].id, values: [12] });
    assert.equal((await next).values[0], 12);
    assert.equal(api.cancel(), false, 'idle worker should be reused');
});

test('reset also cancels a request queued before initialization', async () => {
    const { api, workers } = client();
    const queued = api.request('move', Array(64).fill(-1), 1, 0);
    const rejected = assert.rejects(queued, { name: 'AbortError' });
    assert.equal(api.cancel(), true);
    await rejected;
    workers[0].emit({ type: 'ready' });
    workers[1].emit({ type: 'ready' });
    await api.ready;
    assert.equal(workers[0].sent.length, 0);
});

test('startup failure rejects ready and requests, and reset permits a retry', async () => {
    const { api, workers } = client();
    const readyFailure = assert.rejects(api.ready, /download failed/);
    const response = assert.rejects(api.request('move', Array(64).fill(-1), 1, 0), /download failed/);
    workers[0].emit({ type: 'fatal', error: 'download failed' });
    await Promise.all([readyFailure, response]);
    assert.equal(api.cancel(), true);
    workers[1].emit({ type: 'ready' });
    await api.ready;
});

let engine, messages;
before(async () => {
    messages = [];
    let resolveReady, rejectReady;
    const ready = new Promise((resolve, reject) => { resolveReady = resolve; rejectReady = reject; });
    engine = vm.createContext({ WebAssembly, performance, TextDecoder, TextEncoder, setTimeout, clearTimeout });
    engine.self = engine;
    engine.location = { href: 'https://example.test/worker.js' };
    engine.postMessage = message => {
        if (message.type === 'ready') resolveReady();
        else if (message.type === 'fatal') rejectReady(new Error(message.error));
        else messages.push(message);
    };
    engine.importScripts = () => {
        engine.Module.wasmBinary = fs.readFileSync(path.join(root, 'ai.wasm'));
        vm.runInContext(fs.readFileSync(path.join(root, 'ai.js'), 'utf8'), engine);
    };
    vm.runInContext(fs.readFileSync(path.join(root, 'worker.js'), 'utf8'), engine);
    await ready;
});

function ask(type, board, player = 0, level = 2) {
    const length = messages.length;
    engine.onmessage({ data: { id: length + 1, type, board, player, level } });
    assert.equal(messages.length, length + 1);
    return messages.at(-1);
}
function opening() {
    const b = Array(64).fill(-1); b[27] = b[36] = 1; b[28] = b[35] = 0; return b;
}

test('actual 64 MiB engine returns legal moves and evaluations for either side', () => {
    assert.equal(engine.HEAP8.length, 64 * 1048576);
    for (const [player, legal] of [[0, [19,26,37,44]], [1, [20,29,34,43]]]) {
        const response = ask('move', opening(), player);
        assert.ok(legal.includes(response.move));
        assert.ok(Number.isInteger(response.value) && Math.abs(response.value) <= 64);
        const hints = ask('hint', opening(), player).values;
        assert.equal(hints.length, 64);
        assert.ok(legal.every(cell => Number.isInteger(hints[cell]) && Math.abs(hints[cell]) <= 64));
        assert.ok(legal.every(cell => hints[cell] === hints[legal[0]]));
    }
});

test('pass and terminal positions never return an opponent move', () => {
    const b = Array(64).fill(0); b[0] = -1; b[1] = 1;
    assert.equal(ask('move', b, 1).move, -1);
    assert.equal(ask('move', b, 0).move, 0);
    assert.equal(ask('move', Array(64).fill(0)).move, -1);
});

test('malformed requests fail without breaking the next valid search', () => {
    assert.match(ask('move', [-1]).error, /Invalid/);
    assert.match(ask('move', opening(), 0, 16).error, /Invalid/);
    assert.ok([19,26,37,44].includes(ask('move', opening()).move));
});

test('hints and moves survive a WASM memory growth', () => {
    const before = Array.from(ask('hint', opening()).values);
    const oldHeap = engine.HEAP32;
    const pointer = engine._malloc(80 * 1048576);
    assert.ok(pointer);
    assert.equal(oldHeap.byteLength, 0);
    engine._free(pointer);
    assert.deepEqual(Array.from(ask('hint', opening()).values), before);
    assert.ok([19,26,37,44].includes(ask('move', opening()).move));
});
