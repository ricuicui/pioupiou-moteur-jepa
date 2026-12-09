# pioupiou-moteur-jepa (Node)

Node bindings of Pioupiou moteur JEPA, an open-source JEPA inference engine in Rust (CPU, GGUF models). MIT license.

Website: https://ricuicui.com/modeles/pioupiou-moteur-jepa
Code: https://github.com/ricuicui/pioupiou-moteur-jepa

```
npm install pioupiou-moteur-jepa
```

```js
const { Model } = require('pioupiou-moteur-jepa');
const m = new Model('modele.gguf');
const v = m.encode('Le chat dort');      // Float32Array
const vs = m.encodeBatch(['a', 'b']);
m.close();
```

The package ships the library for macOS arm64. On other systems, build it from the repository (`cargo build --release`) and set `MOTEUR_JEPA_LIB` to the path of `libmoteur_jepa.so` or `moteur_jepa.dll`.

No model is included.
