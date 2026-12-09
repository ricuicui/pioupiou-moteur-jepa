# pioupiou-moteur-jepa (Python)

Python bindings of Pioupiou moteur JEPA, an open-source JEPA inference engine in Rust (CPU, GGUF models). MIT license.

Website: https://ricuicui.com/modeles/pioupiou-moteur-jepa
Code: https://github.com/ricuicui/pioupiou-moteur-jepa

```
pip install pioupiou-moteur-jepa
```

```python
from moteur_jepa import Model
m = Model("modele.gguf")
v = m.encode("Le chat dort")
```

The wheel ships the library for macOS arm64. On other systems, build it from the repository (`cargo build --release`) and set `MOTEUR_JEPA_LIB` to its path. No model is included.
