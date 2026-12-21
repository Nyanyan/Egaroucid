/* Egaroucid for Web, GPL-3.0-or-later */
// The main thread owns no WASM memory and never runs a synchronous search.
var Egaroucid = (function() {
    let worker = null;
    let failure = null;
    let nextId = 0;
    let resolveReady;
    let rejectReady;
    const pending = new Map();
    const api = { ready: null, onError: null, request: request, cancel: cancel };

    function rejectPending(error) {
        pending.forEach(function(request) { request.reject(error); });
        pending.clear();
    }

    function fail(error) {
        failure = error;
        if (worker) worker.terminate();
        worker = null;
        rejectReady(error);
        rejectPending(error);
        if (api.onError) api.onError(error);
    }

    function startWorker() {
        failure = null;
        api.ready = new Promise(function(resolve, reject) {
            resolveReady = resolve;
            rejectReady = reject;
        });
        // Loading can fail before the page has attached its error handler.
        api.ready.catch(function() {});
        try {
            const current = new Worker('worker.js?v=671-worker');
            worker = current;
            current.onmessage = function(event) {
                if (worker !== current) return;
                const message = event.data;
                if (message.type === 'ready') {
                    resolveReady();
                } else if (message.type === 'fatal') {
                    fail(new Error(message.error));
                } else {
                    const request = pending.get(message.id);
                    if (!request) return;
                    pending.delete(message.id);
                    if (message.error) request.reject(new Error(message.error));
                    else request.resolve(message);
                }
            };
            current.onerror = function(event) {
                if (worker !== current) return;
                event.preventDefault();
                fail(new Error(event.message || 'AI worker failed'));
            };
            current.onmessageerror = function() {
                if (worker === current) fail(new Error('Invalid AI worker response'));
            };
        } catch (error) {
            fail(error);
        }
    }

    function request(type, board, level, player) {
        const current = worker;
        // Capture the position now, even if initialization is still in progress.
        const position = Array.from(board);
        return new Promise(function(resolve, reject) {
            const id = ++nextId;
            pending.set(id, { resolve: resolve, reject: reject });
            api.ready.then(function() {
                if (!pending.has(id)) return;
                try {
                    if (current !== worker) throw new DOMException('Search cancelled', 'AbortError');
                    if (failure) throw failure;
                    worker.postMessage({ id: id, type: type, board: position, level: level, player: player });
                } catch (error) {
                    pending.delete(id);
                    reject(error);
                }
            }).catch(function(error) {
                pending.delete(id);
                reject(error);
            });
        });
    }

    function cancel() {
        if (!pending.size && !failure) return false;
        // A stop message cannot interrupt synchronous WASM. Termination can.
        if (worker) worker.terminate();
        worker = null;
        const error = new DOMException('Search cancelled', 'AbortError');
        rejectReady(error);
        rejectPending(error);
        startWorker();
        return true;
    }

    startWorker();
    return api;
})();
