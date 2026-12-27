// The finished module runs a (weightless) Whisper model: a file and samples go in, no exception comes out.
//   node tests/test-wasm-transcribe.cjs [--browser] MODULE_DIR models/for-tests-ggml-tiny.bin
//
// With --browser in a headless Chrome (CHROME=path, else google-chrome or chromium). Node alone is not enough: with
// Emscripten 6.0.2 any string of more than 16 characters ended the program in Chromium, because the heap was a
// resizable ArrayBuffer there. And every array of samples went through Module.HEAPU8, which no longer exists.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const {spawn} = require('node:child_process');

// Runs in Node or, by its source text, in a page.
async function check(module, model) {
    const expect = (ok, what) => {
        if (!ok) throw new Error('failed: ' + what);
    };
    const name = 'a-name-of-more-than-sixteen-characters.bin';
    module.FS_createDataFile('/', name, model, true, true);
    const audio = Float32Array.from({length: 16000}, (_, i) => 0.1 * Math.sin(i * 0.1));
    if (module.asrOpenAsync) { // compute runs on a thread, the page must not wait for it
        while (!module.browserComputeReady()) await new Promise(done => setTimeout(done, 10));
        expect(await new Promise(done => module.asrOpenAsync('/' + name, 'whisper', 2, done)) === true, 'asrOpenAsync');
        expect(Array.isArray(await new Promise(done => module.asrTranscribeAsync(audio, 'en', done))),
            'asrTranscribeAsync');
        return 'asynchronous functions';
    }
    expect(module.asrOpen('/' + name, 'whisper', 1), 'asrOpen');
    expect(Array.isArray(module.asrTranscribe(audio, 'en')), 'asrTranscribe');
    expect(Array.isArray(module.asrTranscribeChunked(audio, 'en', 0, -1)), 'asrTranscribeChunked');
    expect(module.asrTranscribe(new Float32Array(), 'en').length === 0, 'asrTranscribe without samples');
    module.asrClose();
    expect(module.init('/' + name), 'init');
    expect(module.full_default(audio, 'en', false) === 0, 'full_default');
    module.free();
    return 'synchronous functions';
}

function findChrome() {
    if (process.env.CHROME) return process.env.CHROME;
    for (const dir of process.env.PATH.split(path.delimiter))
        for (const name of ['google-chrome', 'chromium', 'chromium-browser'])
            if (fs.existsSync(path.join(dir, name))) return path.join(dir, name);
    throw new Error('no Chrome found, set CHROME');
}

async function inBrowser(dir, model) {
    const page = `<script src="/libwhisper.js"></script><script>
        const report = text => fetch('/result', {method: 'POST', body: text});
        addEventListener('error', e => report('ERROR ' + e.message));
        addEventListener('unhandledrejection', e => report('ERROR ' + (e.reason && e.reason.stack || e.reason)));
        ${check}
        (async () => {
            const model = new Uint8Array(await (await fetch('/model')).arrayBuffer());
            const module = await whisper_factory({print() {}, printErr() {}});
            await report(await check(module, model) + ' in ' + navigator.userAgent.match(/Chrome\\/\\d+/)[0]);
        })();
    </script>`;
    let finish;
    const result = new Promise(done => finish = done);
    const server = http.createServer((request, response) => {
        response.setHeader('Cross-Origin-Opener-Policy', 'same-origin'); // both for SharedArrayBuffer
        response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
        if (request.url === '/result') {
            let text = '';
            request.on('data', part => text += part).on('end', () => { response.end(); finish(text); });
        } else if (request.url === '/') {
            response.setHeader('Content-Type', 'text/html').end(page);
        } else if (request.url === '/model') {
            response.end(model);
        } else if (/^\/libwhisper[\w.]*\.(js|wasm)$/.test(request.url)) {
            response.setHeader('Content-Type', request.url.endsWith('.js') ? 'text/javascript' : 'application/wasm');
            fs.createReadStream(path.join(dir, request.url)).on('error', () => response.destroy()).pipe(response);
        } else {
            response.statusCode = 404;
            response.end();
        }
    });
    await new Promise(done => server.listen(0, '127.0.0.1', done));
    const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'wasm-chrome-'));
    const chrome = spawn(findChrome(), ['--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run',
        '--user-data-dir=' + profile, `http://127.0.0.1:${server.address().port}/`], {stdio: 'ignore'});
    chrome.on('error', error => finish('ERROR ' + error));
    const timer = setTimeout(() => finish('ERROR no result after 120 s'), 120000);
    const text = await result;
    clearTimeout(timer);
    const gone = new Promise(done => chrome.on('exit', done));
    if (chrome.exitCode === null && chrome.kill()) await gone;
    server.closeAllConnections();
    server.close();
    fs.rmSync(profile, {recursive: true, force: true, maxRetries: 5});
    if (text.startsWith('ERROR')) throw new Error(text);
    return text;
}

(async () => {
    const browser = process.argv[2] === '--browser';
    const [dir, modelPath] = process.argv.slice(browser ? 3 : 2);
    const model = fs.readFileSync(modelPath);
    const result = browser ? await inBrowser(path.resolve(dir), model)
        : await check(await require(path.resolve(dir, 'libwhisper.js'))({print() {}, printErr() {}}), model);
    console.log('WASM transcription passed: ' + result);
})().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
