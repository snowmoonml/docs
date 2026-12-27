import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const pages = join(root, 'fern', 'pages');
const origin = 'https://docs.snowmoon.invalid';

function filesUnder(directory) {
  return readdirSync(directory, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => join(entry.parentPath.slice(directory.length + 1), entry.name))
    .sort();
}

function checkLinks() {
  const dist = join(root, 'dist');
  const files = new Set(filesUnder(dist));
  const html = new Map(
    [...files].filter((file) => file.endsWith('.html'))
      .map((file) => [file, readFileSync(join(dist, file), 'utf8')]),
  );
  assert(html.size > 0, 'Build the site with pnpm build first');
  const anchors = new Map(
    [...html].map(([file, page]) => [
      file, new Set([...page.matchAll(/\sid="([^"]+)"/g)].map((match) => match[1])),
    ]),
  );
  const broken = new Set();
  for (const [file, page] of html) {
    const route = basename(file) === 'index.html' ? join(dirname(file), '/') : file;
    for (const [, href] of page.matchAll(/<a\b[^>]*\shref="([^"]*)"[^>]*>/gi)) {
      const url = new URL(href, `${origin}/${route.replace(/^\.?\//, '')}`);
      if (url.origin !== origin) continue;
      const path = decodeURIComponent(url.pathname.slice(1));
      const target = files.has(path) ? path : join(path, 'index.html');
      if (!files.has(target) || (url.hash && html.has(target)
        && !anchors.get(target).has(decodeURIComponent(url.hash.slice(1))))) {
        broken.add(`${file}: ${href}`);
      }
    }
  }
  assert(broken.size === 0, `Broken documentation links:\n${[...broken].join('\n')}`);
  const sidebar = html.get('api/index.html')?.match(/<nav\b[^>]*\baria-label="Main"[^>]*>([\s\S]*?)<\/nav>/)?.[1];
  assert(sidebar, 'Could not find the Lua API sidebar');
  const sidebarLinks = new Set([...sidebar.matchAll(/<a\b[^>]*\shref="([^"]+)"/g)]
    .map(([, href]) => new URL(href, origin).pathname.replace(/\/$/, '')));
  const apiPages = [...html.keys()].filter((file) => file.startsWith('api/'));
  const missing = apiPages.filter((file) => !sidebarLinks.has('/' + file.replace(/\/index\.html$/, '')));
  assert(missing.length === 0, `Missing Lua API sidebar links:\n${missing.join('\n')}`);
  console.log(`Internal links and anchors passed across ${html.size} rendered pages.`);
  console.log(`Sidebar links passed for all ${apiPages.length} Lua API pages.`);
}

const apiProbe = `
local sm = require("snowmoon")
local symbols = {}
local function visit(prefix, values, separator)
    for name, value in pairs(values) do
        if type(name) == "string" and name:sub(1, 1) ~= "_" then
            local symbol = prefix .. separator .. name
            if type(value) == "function" then
                symbols[symbol] = true
            elseif type(value) == "table" and separator == "." then
                visit(symbol, value, ".")
            end
        end
    end
end
local function methods(label, value)
    visit(label, debug.getmetatable(value).__index, ":")
end
visit("sm", sm, ".")
methods("Tensor", sm.zeros({1}))
methods("Generator", sm.random.generator(42))
local weight = sm.zeros({1}, {requires_grad = true})
methods("Optimizer", sm.optim.SGD({weight}, {lr = 0.1}))
methods("Optimizer", sm.optim.AdamW({weight}, {lr = 0.1}))
methods("GradScaler", sm.optim.GradScaler())
methods("Stream", sm.cuda.default_stream())
methods("BatchIterator", sm.data.batches({size = 0, get_batch = function() end}))
local module = sm.nn.Module(function() end)
-- Modules resolve both registered members and methods through __index.
local lookup = debug.getmetatable(module).__index
local index, upvalue, module_methods = 1, debug.getupvalue(lookup, 1)
while upvalue and upvalue ~= "methods" do
    index = index + 1
    upvalue, module_methods = debug.getupvalue(lookup, index)
end
assert(upvalue == "methods" and type(module_methods) == "table", "update the API probe for Module methods")
visit("Module", module_methods, ":")
visit("Module", module, ":")
for symbol in pairs(symbols) do print(symbol) end
`;

function luaBlocks(source, language) {
  return [...source.matchAll(new RegExp('^```' + language + ' *\\n([\\s\\S]*?)^``` *$', 'gm'))]
    .map((match) => match[1].trim());
}

function checkEngine(engine) {
  const launcher = resolve(engine, 'bin', 'snowmoon');
  const scratch = mkdtempSync(join(tmpdir(), 'snowmoon-docs-'));
  const env = { ...process.env };
  for (const setting of ['LUA_INIT', 'LUA_INIT_5_1', 'LUA_PATH', 'LUA_CPATH', 'SNOWMOON_LUAJIT']) {
    delete env[setting];
  }
  const run = (script, ...args) => execFileSync(launcher, ['run', script, ...args], {
    cwd: scratch, env, encoding: 'utf8', timeout: 10000, stdio: ['ignore', 'pipe', 'pipe'],
  }).trim();
  const readPage = (file) => readFileSync(join(pages, file), 'utf8');
  try {
    writeFileSync(join(scratch, 'api.lua'), apiProbe);
    const symbols = run('api.lua').split('\n').sort();
    const documented = new Set();
    for (const file of filesUnder(join(pages, 'api')).filter((name) => name.endsWith('.md'))) {
      const signature = luaBlocks(readPage(join('api', file)), 'lua')[0] ?? '';
      for (const [, symbol] of signature.matchAll(/\b(sm(?:\.\w+)+|\w+:\w+)\s*\(/g)) {
        documented.add(symbol);
      }
    }
    const missing = symbols.filter((symbol) => !documented.has(symbol));
    assert(missing.length === 0, `Missing API reference signatures:\n${missing.join('\n')}`);
    console.log(`API coverage passed for ${symbols.length} engine functions and methods.`);

    const examples = [
      'training.md', 'numerics.md', 'checkpoints.md', 'training-epochs.md',
      'api/autograd/transforms.md', 'api/tensor/selection.md',
      'api/tensor/sum.md', 'api/tensor/max.md', 'api/tensor/reshape.md',
      'api/tensor/scatter-add.md', 'api/tensor/take-along-axis.md',
      'api/generation/index.md', 'api/nn/transformer-wrapper.md', 'api/optim/adafactor.md',
      'api/optim/shampoo.md', 'api/metrics/confusion-matrix.md', 'api/metrics/ranking.md',
      'api/nn/cross-entropy.md', 'api/nn/attention.md', 'api/nn/scaled-dot-product-attention.md',
      'api/nn/binary-cross-entropy-with-logits.md',
      'api/nn/rope.md', 'api/nn/rope-tables.md',
      'api/nn/rms-norm.md', 'api/nn/rms-norm-module.md',
      'api/nn/silu.md',
      'api/optim/step-with-grads.md',
      'api/checkpoint/with-tensors.md',
    ];
    for (const file of examples) {
      const source = readPage(file);
      const script = basename(file, '.md') + '.lua';
      const standalone = luaBlocks(source, 'lua').find((block) => block.includes('require("snowmoon")'));
      const [expected] = luaBlocks(source, 'text');
      assert(standalone && expected, `Expected standalone Lua and output in ${file}`);
      writeFileSync(join(scratch, script), standalone);
      if (file === 'checkpoints.md') {
        const full = run(script, 'full.chk', '3');
        const partial = run(script, 'partial.chk', '2');
        const resumed = run(script, 'resumed.chk', '3', 'partial.chk');
        const updates = (output) => output.split('\n').filter((line) => line.startsWith('update '));
        assert.equal(resumed, expected, `${file}: resumed output differs`);
        assert.deepEqual([...updates(partial), ...updates(resumed)], updates(full));
        assert.deepEqual(readFileSync(join(scratch, 'full.chk')), readFileSync(join(scratch, 'resumed.chk')));
      } else if (file === 'training-epochs.md') {
        const full = run(script, 'cpu', 'epochs-full.chk', '6');
        const summarize = (output) => {
          const result = /^validation epoch 2 \| loss (\S+) \| (\d+\/\d+) correct$/.exec(output.split('\n').at(-1));
          assert(result, `${file}: expected an epoch-two validation summary`);
          return { loss: Number(result[1]), accuracy: result[2] };
        };
        const measured = summarize(full);
        const documented = summarize(expected);
        assert.equal(measured.accuracy, documented.accuracy);
        assert(Math.abs(measured.loss - documented.loss) < 1e-6, `${file}: final validation loss differs`);
        for (const cut of ['3', '4']) {
          const part = `epochs-part-${cut}.chk`;
          const result = `epochs-resumed-${cut}.chk`;
          const partial = run(script, 'cpu', part, cut);
          const resumed = run(script, 'cpu', result, '6', part);
          assert.equal(`${partial}\n${resumed}`, full, `${file}: resumed log differs after update ${cut}`);
          assert(readFileSync(join(scratch, result)).equals(readFileSync(join(scratch, 'epochs-full.chk'))),
            `${file}: resumed checkpoint differs after update ${cut}`);
        }
      } else {
        assert.equal(run(script), expected, `${file}: output differs`);
      }
      console.log(`Lua example passed in ${file}.`);
    }
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

const args = process.argv.slice(2);
try {
  if (args.length === 0) {
    checkLinks();
  } else if (args.length === 2 && args[0] === '--engine') {
    checkEngine(args[1]);
  } else {
    throw new Error('Usage: pnpm check:docs or pnpm check:engine ENGINE_CHECKOUT');
  }
} catch (error) {
  console.error(error.message);
  if (error.stderr && !error.message.includes(error.stderr)) console.error(error.stderr.trim());
  process.exitCode = 1;
}
