// © 2026 Tony dev web. SPDX-License-Identifier: MIT
// npm install && npm test (needs target/release/libmoteur_jepa and models/jepa-test-f16.gguf).
'use strict';
const assert = require('assert');
const path = require('path');
const { Model, version } = require('./index');

const m = new Model(path.join(__dirname, '..', '..', 'models', 'jepa-test-f16.gguf'));
assert.strictEqual(m.meta('general.architecture'), 'jepa');
const a = m.encode('Le chat dort');
assert.strictEqual(a.length, m.nEmbd);
const [b] = m.encodeBatch(['Le chat dort', 'Il pleut'], { threads: 2 });
assert.deepStrictEqual(Array.from(a), Array.from(b));
assert.strictEqual(m.tokenize('Été 2024').length, 10);
assert.throws(() => new Model('/no/such/file.gguf'));
m.close();
console.log('ok', version());
