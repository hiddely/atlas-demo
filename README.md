# Atlas demo: verifiable search over Wikipedia

Static front end of the Atlas demo, served at <https://hiddely.github.io/atlas-demo/>.

You type a question; the page embeds it locally, sends a 128-byte vector to the search service, and gets
back passages from Wikipedia together with a zero-knowledge proof that these are exactly the results of the
search algorithm on the committed index. The page verifies that proof in the browser before showing anything.

| File | What it is |
| --- | --- |
| `index.html` | The page |
| `how.js`, `how.css` | The "How it works" tab: HNSW search and the fixed-shape version Atlas proves, on a toy graph |
| `verifier.wasm` | The proof verifier, compiled to WebAssembly |
| `vk.bin` | The verifier key: the commitment to the index that proofs are checked against |
| `manifest.json` | Corpus description and hashes |
| `params.json`, `pca.f32` | Query embedding parameters (bge-small-en-v1.5, reduced to 128 dimensions, 8 bits each) |
| `config.json` | Address of the search and proof service |

This is a development build. The setup uses a development SRS with a known trapdoor, so its proofs
demonstrate the protocol and its performance, not production security.

Passage text is from English Wikipedia, CC BY-SA 4.0; every result links to the exact revision used.
