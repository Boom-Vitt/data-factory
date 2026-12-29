import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const binary = require('../scripts/binary.js');

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function buildMinimalZip(entries) {
  // Build a minimal uncompressed (store) ZIP archive with custom entry names and optional symlink mode.
  const localParts = [];
  const cdParts = [];
  let offset = 0;

  for (const { name, content = Buffer.from('ok'), isSymlink = false } of entries) {
    const nameBuf = Buffer.from(name, 'utf8');
    const local = Buffer.alloc(30 + nameBuf.length + content.length);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4);
    local.writeUInt32LE(content.length, 18);
    local.writeUInt32LE(content.length, 22);
    local.writeUInt16LE(nameBuf.length, 26);
    nameBuf.copy(local, 30);
    content.copy(local, 30 + nameBuf.length);
    localParts.push(local);

    const cd = Buffer.alloc(46 + nameBuf.length);
    cd.writeUInt32LE(0x02014b50, 0);
    cd.writeUInt16LE(0x031e, 4); // Unix creator
    cd.writeUInt16LE(20, 6);
    cd.writeUInt32LE(content.length, 20);
    cd.writeUInt32LE(content.length, 24);
    cd.writeUInt16LE(nameBuf.length, 28);
    const unixMode = isSymlink ? 0o120777 : 0o100755;
    cd.writeUInt32LE((unixMode << 16) >>> 0, 38);
    cd.writeUInt32LE(offset, 42);
    nameBuf.copy(cd, 46);
    cdParts.push(cd);

    offset += local.length;
  }

  const cdBuf = Buffer.concat(cdParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(cdBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);

  return Buffer.concat([...localParts, cdBuf, eocd]);
}

function makeTarGz(tmpDir, buildFilesFn) {
  const stageDir = path.join(tmpDir, `stage-${crypto.randomBytes(4).toString('hex')}`);
  fs.mkdirSync(stageDir, { recursive: true });
  const args = buildFilesFn(stageDir);
  const tarPath = path.join(tmpDir, `archive-${crypto.randomBytes(4).toString('hex')}.tar.gz`);
  const res = spawnSync('tar', ['-czf', tarPath, '-C', stageDir, ...args], { stdio: 'pipe' });
  assert.equal(res.status, 0, `tar create failed: ${res.stderr?.toString('utf8')}`);
  return fs.readFileSync(tarPath);
}

test('isValidRepo accepts owner/repo and rejects traversal or injection', () => {
  assert.equal(binary.isValidRepo('Boom-Vitt/panyaforge'), true);
  assert.equal(binary.isValidRepo('a/b.c_d-1'), true);

  for (const bad of [
    '',
    'Boom-Vitt',
    'Boom-Vitt/panyaforge/extra',
    '../evil/repo',
    'owner/..',
    'owner/.',
    'owner/a..b',
    'evil.com/repo',
    'owner/repo?foo=bar',
    'owner/repo#frag',
    'owner/repo\nnewline',
  ]) {
    assert.equal(binary.isValidRepo(bad), false, `expected invalid repo: ${JSON.stringify(bad)}`);
  }
});

test('parseSha256Sums and verifyBufferSha256 fail closed on malformed or mismatched hashes', () => {
  const payload = Buffer.from('native-binary-bytes');
  const goodHash = sha256Hex(payload);
  const badHash = '0'.repeat(64);
  const sums = binary.parseSha256Sums(
    [
      '# comment line',
      `${goodHash}  panyaforge-x86_64-unknown-linux-gnu.tar.gz`,
      `${badHash} *./panyaforge-x86_64-pc-windows-msvc.zip`,
      `${goodHash}  ../escape/panyaforge-evil.tar.gz`,
      'not-a-hash  panyaforge-bad.tar.gz',
    ].join('\n')
  );

  assert.equal(sums.get('panyaforge-x86_64-unknown-linux-gnu.tar.gz'), goodHash);
  assert.equal(sums.get('panyaforge-x86_64-pc-windows-msvc.zip'), badHash);
  assert.equal(sums.has('panyaforge-evil.tar.gz'), false);
  assert.equal(sums.has('panyaforge-bad.tar.gz'), false);

  assert.equal(binary.verifyBufferSha256(payload, goodHash), true);
  assert.equal(binary.verifyBufferSha256(payload, goodHash.toUpperCase()), true);
  assert.equal(binary.verifyBufferSha256(payload, badHash), false);
  assert.equal(binary.verifyBufferSha256(payload, 'short'), false);
});

test('isSafeArchiveEntry and validateZipBuffer reject tar-slip, zip-slip, and symlinks', () => {
  assert.equal(binary.isSafeArchiveEntry('panyaforge'), true);
  assert.equal(binary.isSafeArchiveEntry('bin/panyaforge'), true);

  for (const unsafe of [
    '',
    '/etc/passwd',
    '\\windows\\system32\\evil.dll',
    'C:\\evil.exe',
    '../panyaforge',
    'sub/../../escape',
    'sub\\..\\..\\escape',
    'bad\x00name',
  ]) {
    assert.equal(binary.isSafeArchiveEntry(unsafe), false, `expected unsafe entry: ${JSON.stringify(unsafe)}`);
  }

  assert.equal(binary.validateTarVerboseListing('-rwxr-xr-x 0/0 12 2026-01-01 00:00 panyaforge\n'), true);
  assert.equal(binary.validateTarVerboseListing('lrwxrwxrwx 0/0 0 2026-01-01 00:00 panyaforge -> /etc/passwd\n'), false);
  assert.equal(binary.validateTarVerboseListing('hrwxr-xr-x 0/0 0 2026-01-01 00:00 panyaforge link to /etc/passwd\n'), false);

  const safeZip = buildMinimalZip([{ name: 'panyaforge.exe' }]);
  const traversalZip = buildMinimalZip([{ name: '../panyaforge.exe' }]);
  const absZip = buildMinimalZip([{ name: '/tmp/panyaforge.exe' }]);
  const symlinkZip = buildMinimalZip([{ name: 'panyaforge.exe', isSymlink: true }]);

  assert.equal(binary.validateZipBuffer(safeZip), true);
  assert.equal(binary.validateZipBuffer(traversalZip), false);
  assert.equal(binary.validateZipBuffer(absZip), false);
  assert.equal(binary.validateZipBuffer(symlinkZip), false);
});

test('downloadPrebuiltBinary verifies SHA256SUMS, blocks tampering and symlink tarballs, and installs valid binary', async () => {
  if (process.platform === 'win32') return;

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'panyaforge-installer-test-'));
  try {
    const target = 'x86_64-unknown-linux-gnu';
    const assetName = `panyaforge-${target}.tar.gz`;
    const version = '0.3.0';

    const validTar = makeTarGz(tmpDir, (stageDir) => {
      const binFile = path.join(stageDir, 'panyaforge');
      fs.writeFileSync(binFile, '#!/bin/sh\necho ok\n', { mode: 0o755 });
      return ['panyaforge'];
    });
    const validHash = sha256Hex(validTar);

    const symlinkTar = makeTarGz(tmpDir, (stageDir) => {
      fs.symlinkSync('/etc/passwd', path.join(stageDir, 'panyaforge'));
      return ['panyaforge'];
    });
    const symlinkHash = sha256Hex(symlinkTar);

    const makeMockFetch = (routes) => async (url) => {
      if (!(url in routes)) {
        return { ok: false, status: 404, text: async () => '', arrayBuffer: async () => new ArrayBuffer(0) };
      }
      const val = routes[url];
      if (typeof val === 'string') {
        return { ok: true, status: 200, text: async () => val };
      }
      return {
        ok: true,
        status: 200,
        arrayBuffer: async () => val.buffer.slice(val.byteOffset, val.byteOffset + val.byteLength),
      };
    };

    const base = `https://github.com/Boom-Vitt/panyaforge/releases/download/v${version}`;
    const dest = path.join(tmpDir, 'out', 'panyaforge');

    // 1. Invalid PANYAFORGE_REPO fails closed without calling fetch
    let fetchCalled = false;
    assert.equal(
      await binary.downloadPrebuiltBinary(dest, {
        repo: '../evil/repo',
        target,
        version,
        isWin: false,
        fetchImpl: async () => {
          fetchCalled = true;
          throw new Error('should not fetch');
        },
      }),
      null
    );
    assert.equal(fetchCalled, false);

    // 2. Missing SHA256SUMS.txt fails closed
    assert.equal(
      await binary.downloadPrebuiltBinary(dest, {
        repo: 'Boom-Vitt/panyaforge',
        target,
        version,
        isWin: false,
        fetchImpl: makeMockFetch({ [`${base}/${assetName}`]: validTar }),
      }),
      null
    );

    // 3. Missing asset entry in SHA256SUMS.txt fails closed
    assert.equal(
      await binary.downloadPrebuiltBinary(dest, {
        repo: 'Boom-Vitt/panyaforge',
        target,
        version,
        isWin: false,
        fetchImpl: makeMockFetch({
          [`${base}/SHA256SUMS.txt`]: `${validHash}  other-asset.tar.gz\n`,
          [`${base}/${assetName}`]: validTar,
        }),
      }),
      null
    );

    // 4. Mismatched SHA-256 fails closed
    assert.equal(
      await binary.downloadPrebuiltBinary(dest, {
        repo: 'Boom-Vitt/panyaforge',
        target,
        version,
        isWin: false,
        fetchImpl: makeMockFetch({
          [`${base}/SHA256SUMS.txt`]: `${'a'.repeat(64)}  ${assetName}\n`,
          [`${base}/${assetName}`]: validTar,
        }),
      }),
      null
    );

    // 5. Tarball containing symlink is rejected BEFORE extraction even if SHA-256 matches
    assert.equal(
      await binary.downloadPrebuiltBinary(dest, {
        repo: 'Boom-Vitt/panyaforge',
        target,
        version,
        isWin: false,
        fetchImpl: makeMockFetch({
          [`${base}/SHA256SUMS.txt`]: `${symlinkHash}  ${assetName}\n`,
          [`${base}/${assetName}`]: symlinkTar,
        }),
      }),
      null
    );
    assert.equal(fs.existsSync(dest), false);

    // 6. Valid SHA-256 + clean tarball installs executable binary
    const installed = await binary.downloadPrebuiltBinary(dest, {
      repo: 'Boom-Vitt/panyaforge',
      target,
      version,
      isWin: false,
      fetchImpl: makeMockFetch({
        [`${base}/SHA256SUMS.txt`]: `${validHash}  ${assetName}\n`,
        [`${base}/${assetName}`]: validTar,
      }),
    });
    assert.equal(installed, dest);
    assert.equal(fs.existsSync(dest), true);
    assert.equal(fs.readFileSync(dest, 'utf8'), '#!/bin/sh\necho ok\n');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
