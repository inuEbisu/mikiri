# Mikiri

Mikiri is a C++ inference engine for three-player and four-player Riichi Mahjong.
It reads MJAI events from one player's perspective and returns a move or a ranked
list of options. You can use it from the command line, C, Python or a browser.

To play or review a game, open [Miai Mahjong](https://riichi.miai.moe/) or
[download Miai Riichi Viewer](https://github.com/nanomena/miai-riichi-viewer/releases).

On x86-64, CMake builds with GCC or Clang select the matrix kernel at runtime.
They use AVX-512 or AVX2 with FMA on supported CPUs and retain the baseline
kernel for other x86-64 CPUs.

On macOS, CMake enables Apple Accelerate BLAS (`-DMIKIRI_USE_ACCELERATE=ON`) by
default for matrix multiplication. Pass `-DMIKIRI_USE_ACCELERATE=OFF` to disable
it.

The end-to-end training pipeline will be released in a separate repository once it has been cleaned up. 
An earlier version of the pipeline, used for Dou Dizhu, is available at 
[AtaraxosAI/doudizhu](https://github.com/AtaraxosAI/doudizhu). 
Mahjong training follows a recipe similar to the default hyperparameters in the 
[FTT paper](https://arxiv.org/abs/2611.35759).

## Model packages

All bindings read the same [`mikiri_v1` format](spec/format_v1.md).

| Players | Game | Encoding | Browser client |
| --- | --- | --- | --- |
| Four | `riichi_4p` | `riichi-4p-2612` | `Riichi4P` |
| Three | `riichi_3p` | `riichi-3p-2612` | `Riichi3P` |

Supply a matching model package separately. Each session sees one seat's private
hand and the public events. Use `?` for hidden tiles. A hand with missing private
tiles cannot produce a decision.

## Session inputs

Select a bot by ID when opening a session. The engine reads its own
[`mikiri.json`](mikiri.json) beside the native library, CLI or WebAssembly
module at startup. Restart after editing it. The example defines A, B and C
separately for each table size. Four-player H and C have the same placement bonuses. The caller
selects the model package independently of the bot ID, so the two bots can use
different weights. Four-player B uses `[6, 6, 6, 1]`, giving
finish bonuses of +45, +15, −15 and −45 pt before the raw score adjustment.
A bot stays fixed for the session's lifetime.
Python callers can enumerate the IDs with `lib.bots(3)` or `lib.bots(4)`.

Use `lib.scoring(players, bot)` for the same catalog entry used at inference time.
Its `place_points` are finish bonuses in raw score points. Add the final score minus
the starting score and divide by `points_per_pt` (10,500 for three players, 10,000 for
four). Use `pt(value)` for option values on that same scale. Three-player A, B and C
pay +50/−10/−40, +40/0/−40 and +40/+10/−50 pt before the raw score adjustment. A bot without a raw-score equivalent returns
`None`. Preserve unavailable numbers as unavailable when displaying decisions.

## Native build

Use CMake 3.16 or later and a C++17 compiler. The build produces a static library,
a shared C interface and the CLI. For a build tuned to the current CPU, add
`-DMIKIRI_ENABLE_NATIVE_ARCH=ON` to the Release configuration.

```sh
# Each runtime target receives mikiri.json beside its binary.
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native
build/native/mikiri-cli --model game.mikiri --seat 0 --bot A
```

Pass one JSON event per line on standard input. Live mode replies with an MJAI
action or `{"type":"none"}` for each event. On a riichi declaration, the session
selects the discard together with the declaration. When it receives the echoed
`reach`, it returns the selected `dahai` without another forward pass.

Use `--analyze --top-k <count>` to see ranked moves, including combined `reach_dahai`
candidates. Add `--outcome` for a package with an outcome decoder. The C headers
are [core/c_api.h](src/mikiri/core/c_api.h) and
[riichi/session_c_api.h](src/mikiri/riichi/session_c_api.h).

## Python

Load the models that run together through one `MikiriLibrary`. Each active
inference call borrows exclusive scratch buffers from that library. Calls can
overlap, and sequential calls reuse the buffers even across models and threads.
Closing the last model releases the buffers. Finish all calls on a model before
closing it. Weights, rings and outputs remain independent.

The ctypes binding requires Python 3.10 or later and NumPy. `load_file` passes
a Python path to `mikiri_model_load_file` as UTF-8. Windows uses the native
wide path, so model directories can contain characters outside the system code page.
The Windows CLI also reads `--model` from the wide command line.

On Linux, run `export PYTHONPATH=bindings/python` from the repository root.

```python
from mikiri import MikiriLibrary

def open_session(seat, bot):
    lib = MikiriLibrary("build/native/libmikiri_c.so")
    model = lib.load_file("game.mikiri")
    session = model.new_mjai_session(
        seat = seat, bot = bot,
    )
    session.feed({"type": "start_game"})
    return session
```

Send the opening `start_kyoku` and subsequent events in order with `feed`.
Use `probe` for a hypothetical continuation within the same hand. A probe leaves
the live session unchanged. Threads can share a loaded model and use separate
sessions. Each hand starts with an empty history.

### Preparing observations without weights

For model-free preparation, call
`library.new_projector(players=players, seat=seat, east_only=east_only, bot=bot)`.
Pass one private MJAI event to `projector.apply(event)` at a time. A marker
returns `None`. A frame contains cells, the legal mask, held physical tile IDs
and pairs of policy IDs and MJAI actions. A declaration is a single
`reach_dahai` action. `projector.probe(event)` reads a branch without changing
the private stream. Call `projector.close()` when finished.

### Moving a session between workers

Keep the original MJAI events and session inputs. Save `session.export_cache()`
alongside the event prefix. The bytes contain the live KV slots and any pending
riichi discard. A new worker reconstructs the table from the opening
`start_game` (if present) and the events since the latest `start_kyoku`, including
that event. Use the original bot ID.

For a session with fixed inputs, the receiving worker can use this function.

```python
def resume(model, settings, events, cache):
    session = model.new_mjai_session(**settings)
    for event in events:
        session.apply_event_only(event)
    if not session.import_cache(cache):
        session.close()
        session = model.new_mjai_session(**settings)
        session.feed(events)
    return session
```

Replay runs without inference. Import checks the SHA-256 of the complete package,
the seat and conditioning, and the replayed prefix, including events that
produce no frames. A miss leaves the session unchanged. Rebuild before calling
`feed`, `probe` or `export_cache` on a session with replayed frames. Treat the
cache as disposable, trusted local data. Publish it atomically with its prefix.
The checks identify the source of the cache and do not verify payload integrity.

For pre-encoded frames, `model.wrap_ring(storage, position=position,
model_sha256=digest)` borrows a writable C-contiguous array. Its layout is
`[layers, 2, keys * temporal_kv_heads, window - 1, temporal_head_dim]`.
Use two bytes per element for BF16 and four for FP32. Save the package digest
from `model.info.model_sha256` and the ring position with the event prefix.
Verify that prefix before borrowing the array again. Keep the storage mapped
and exclusively available until `ring.close()`. The ring writes in place.
Projection with `apply_and_project` and formatting with `format_external_result`
can use an external ring without allocating a second KV buffer in the session.

## Browser

Build the JavaScript modules with TypeScript 5.7 or later and the WebAssembly
module with Emscripten. Run these commands from the repository root.

```sh
cd bindings/web
npm run build:js
npm run build:wasm
```

Serve `dist/` and `wgsl/` together. The worker uses WebAssembly for MJAI
processing and can run inference on WebGPU or WebAssembly. With `backend: "auto"`
it uses WebAssembly if WebGPU is unavailable. Bundlers can import the source
package as `@miai/mikiri-web`. Pass a bot ID to `create`.

```js
import { Riichi4P } from "/dist/index.js";

async function openSession(seat, bot) {
  const client = await Riichi4P.create({
    modelUrl: "/models/game.mikiri",
    wasmUrl: "/dist/mikiri.mjs",
    seat,
    bot,
    backend: "auto",
  });
  await client.feed({ type: "start_game" });
  return client;
}
```

## Tests

The native tests use pytest, NumPy and CMake. They build a Debug library and CLI
and construct small model packages locally. The SDK tests use Node.js 22.18 or
later and simulate browser devices and storage. On Node.js 22.6 through 22.17
add `--experimental-strip-types` before `--test`.

```sh
PYTHONPATH=bindings/python python -m pytest -q tests
node --test bindings/web/tests/mikiri_web.test.ts
```

## License

Mikiri is distributed under the [MIT License](LICENSE). Model weights are
distributed separately under their own terms.
