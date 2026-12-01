/* Egaroucid for Web, GPL-3.0-or-later */
// Start independently of the board, charts, images and social widgets.
var Egaroucid = {};
var engineResolve;
var engineReject;
Egaroucid.ready = new Promise(function(resolve, reject) {
    engineResolve = resolve;
    engineReject = reject;
});
// The UI may not have loaded yet when a download fails.
Egaroucid.ready.catch(function() {});

var Module = {
    noInitialRun: true,
    locateFile: function(path) {
        return path === 'ai.wasm' ? 'ai.wasm?v=671-64m' : path;
    },
    onAbort: function(reason) {
        engineReject(new Error(String(reason)));
    },
    onRuntimeInitialized: function() {
        var pointer = 0;
        try {
            pointer = _malloc(4);
            if (!pointer || _init_ai(pointer) !== 0) {
                throw new Error('AI initialization failed');
            }
            engineResolve();
        } catch (error) {
            engineReject(error);
        } finally {
            if (pointer) _free(pointer);
        }
    }
};

var engineScript = document.createElement('script');
engineScript.src = 'ai.js?v=671-64m';
engineScript.async = true;
engineScript.onerror = function() {
    engineReject(new Error('AI download failed'));
};
document.head.appendChild(engineScript);
