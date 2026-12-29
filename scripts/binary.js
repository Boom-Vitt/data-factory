'use strict';

const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const PKG_ROOT = path.resolve(__dirname, '..');
const PKG = require(path.join(PKG_ROOT, 'package.json'));
const DEFAULT_REPO = 'Boom-Vitt/panyaforge';
const REPO = (process.env.PANYAFORGE_REPO || DEFAULT_REPO).trim();
const VERSION = PKG.version || '0.3.0';
const IS_WIN = process.platform === 'win32';
const BIN_NAME = IS_WIN ? 'panyaforge.exe' : 'panyaforge';

function isValidRepo(repo) {
  if (typeof repo !== 'string') return false;
  const parts = repo.split('/');
  if (parts.length !== 2) return false;
  const [owner, name] = parts;
  return (
    /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$/.test(owner) &&
    /^[A-Za-z0-9_.-]{1,100}$/.test(name) &&
    name !== '.' &&
    name !== '..' &&
    !name.includes('..')
  );
}

function parseSha256Sums(text) {
  const map = new Map();
  if (typeof text !== 'string') return map;
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const match = line.match(/^([0-9a-fA-F]{64})\s+\*?(.+)$/);
    if (!match) continue;
    const hash = match[1].toLowerCase();
    const filename = path.basename(match[2].trim());
    if (filename) map.set(filename, hash);
  }
  return map;
}

function verifyBufferSha256(buf, expectedHex) {
  if (!Buffer.isBuffer(buf) || typeof expectedHex !== 'string') return false;
  const normalized = expectedHex.trim().toLowerCase();
  if (!/^[0-9a-f]{64}$/.test(normalized)) return false;
  const actualHex = crypto.createHash('sha256').update(buf).digest('hex');
  return crypto.timingSafeEqual(Buffer.from(actualHex, 'ascii'), Buffer.from(normalized, 'ascii'));
}

function logErr(msg) {
  process.stderr.write(`[panyaforge] ${msg}\n`);
}

function getTargetTriple() {
  const key = `${process.platform}/${process.arch}`;
  const map = {
    'darwin/arm64': 'aarch64-apple-darwin',
    'darwin/x64': 'x86_64-apple-darwin',
    'linux/x64': 'x86_64-unknown-linux-gnu',
    'linux/arm64': 'aarch64-unknown-linux-gnu',
    'win32/x64': 'x86_64-pc-windows-msvc',
  };
  return map[key] || null;
}

function isNativeExecutable(filePath) {
  if (!filePath) return false;
  try {
    const real = fs.realpathSync(filePath);
    const selfReal = fs.realpathSync(path.join(PKG_ROOT, 'bin', 'panyaforge.js'));
    if (real === selfReal) return false;
    const st = fs.statSync(real);
    if (!st.isFile()) return false;
    // Skip JS shims to avoid recursive spawn loops.
    const fd = fs.openSync(real, 'r');
    const head = Buffer.alloc(64);
    const n = fs.readSync(fd, head, 0, 64, 0);
    fs.closeSync(fd);
    const prefix = head.subarray(0, n).toString('utf8');
    if (prefix.startsWith('#!/usr/bin/env node') || prefix.includes('panyaforge.js')) {
      return false;
    }
    if (!IS_WIN) {
      fs.accessSync(real, fs.constants.X_OK);
    }
    return true;
  } catch {
    return false;
  }
}

function findInPath() {
  const pathEnv = process.env.PATH || '';
  const dirs = pathEnv.split(path.delimiter).filter(Boolean);
  for (const dir of dirs) {
    const candidate = path.join(dir, BIN_NAME);
    if (isNativeExecutable(candidate)) {
      return fs.realpathSync(candidate);
    }
  }
  const homeBin = path.join(os.homedir(), '.local', 'bin', BIN_NAME);
  if (isNativeExecutable(homeBin)) return fs.realpathSync(homeBin);
  const cargoBin = path.join(os.homedir(), '.cargo', 'bin', BIN_NAME);
  if (isNativeExecutable(cargoBin)) return fs.realpathSync(cargoBin);
  return null;
}

function getCacheBinPath() {
  const base =
    process.env.XDG_CACHE_HOME ||
    (IS_WIN
      ? process.env.LOCALAPPDATA || path.join(os.homedir(), 'AppData', 'Local')
      : path.join(os.homedir(), '.cache'));
  return path.join(base, 'panyaforge', `v${VERSION}`, BIN_NAME);
}

function findExistingBinary() {
  const candidates = [
    process.env.PANYAFORGE_BIN,
    path.join(PKG_ROOT, 'vendor', BIN_NAME),
    getCacheBinPath(),
    path.join(PKG_ROOT, 'target', 'release', BIN_NAME),
    path.join(PKG_ROOT, 'target', 'debug', BIN_NAME),
  ];
  for (const c of candidates) {
    if (isNativeExecutable(c)) return fs.realpathSync(c);
  }
  return findInPath();
}

async function downloadPrebuiltBinary(destPath) {
  const target = getTargetTriple();
  if (!target) return null;
  if (!isValidRepo(REPO)) {
    logErr(`Refusing download: invalid PANYAFORGE_REPO value ${JSON.stringify(REPO)}.`);
    return null;
  }
  const ext = IS_WIN ? 'zip' : 'tar.gz';
  const assetName = `panyaforge-${target}.${ext}`;
  const releaseBase = `https://github.com/${REPO}/releases/download/v${VERSION}`;
  const archiveUrl = `${releaseBase}/${assetName}`;
  const sumsUrl = `${releaseBase}/SHA256SUMS.txt`;

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'panyaforge-dl-'));
  try {
    let sumsRes;
    try {
      sumsRes = await fetch(sumsUrl, { redirect: 'follow' });
    } catch {
      return null;
    }
    if (!sumsRes || !sumsRes.ok) {
      logErr(`Refusing unverified binary download: SHA256SUMS.txt unavailable for v${VERSION}.`);
      return null;
    }
    const sumsMap = parseSha256Sums(await sumsRes.text());
    const expectedHash = sumsMap.get(assetName);
    if (!expectedHash) {
      logErr(`Refusing unverified binary download: ${assetName} missing from SHA256SUMS.txt.`);
      return null;
    }

    let res;
    try {
      res = await fetch(archiveUrl, { redirect: 'follow' });
    } catch {
      return null;
    }
    if (!res || !res.ok) return null;

    const buf = Buffer.from(await res.arrayBuffer());
    if (!verifyBufferSha256(buf, expectedHash)) {
      logErr(`SHA-256 verification failed for ${assetName}; aborting installation.`);
      return null;
    }

    const archivePath = path.join(tmpDir, `panyaforge.${ext}`);
    fs.writeFileSync(archivePath, buf);

    const extractDir = path.join(tmpDir, 'out');
    fs.mkdirSync(extractDir, { recursive: true });
    const extract = IS_WIN
      ? spawnSync(
          'powershell',
          [
            '-NoProfile',
            '-Command',
            `Expand-Archive -Path '${archivePath.replace(/'/g, "''")}' -DestinationPath '${extractDir.replace(/'/g, "''")}' -Force`,
          ],
          { stdio: 'pipe' }
        )
      : spawnSync('tar', ['-xzf', archivePath, '-C', extractDir], { stdio: 'pipe' });

    if (extract.status !== 0) return null;

    const extractedBin = findBinaryRecursive(extractDir);
    if (!extractedBin) return null;

    // Guard against symlink/path traversal escapes outside the extraction directory.
    const extractReal = fs.realpathSync(extractDir);
    const binReal = fs.realpathSync(extractedBin);
    const rel = path.relative(extractReal, binReal);
    if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
      logErr('Refusing extracted binary outside extraction directory.');
      return null;
    }

    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    fs.copyFileSync(binReal, destPath);
    if (!IS_WIN) fs.chmodSync(destPath, 0o755);
    return destPath;
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore temp cleanup failures.
    }
  }
}

function findBinaryRecursive(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name === BIN_NAME) return full;
    if (entry.isDirectory()) {
      const nested = findBinaryRecursive(full);
      if (nested) return nested;
    }
  }
  return null;
}

function tryBuildFromLocalCargo(silent) {
  const cargoToml = path.join(PKG_ROOT, 'Cargo.toml');
  if (!fs.existsSync(cargoToml)) return null;
  const check = spawnSync('cargo', ['--version'], { stdio: 'pipe' });
  if (check.status !== 0) return null;
  if (!silent) {
    logErr('Building native PanyaForge binary with cargo (first run only)...');
  }
  const res = spawnSync('cargo', ['build', '--release', '--bin', 'panyaforge'], {
    cwd: PKG_ROOT,
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  if (res.status === 0) {
    const built = path.join(PKG_ROOT, 'target', 'release', BIN_NAME);
    if (isNativeExecutable(built)) return built;
  }
  return null;
}

async function ensureBinary(opts) {
  const quiet = Boolean(opts && opts.quiet);
  const allowCargoFallback = !opts || opts.allowCargoFallback !== false;

  const existing = findExistingBinary();
  if (existing) return existing;

  const dest = getCacheBinPath();
  if (!quiet) {
    logErr(`Downloading PanyaForge v${VERSION} native binary...`);
  }
  const downloaded = await downloadPrebuiltBinary(dest);
  if (downloaded && isNativeExecutable(downloaded)) return downloaded;

  if (allowCargoFallback) {
    const built = tryBuildFromLocalCargo(quiet);
    if (built) return built;
  }

  return null;
}

module.exports = {
  BIN_NAME,
  PKG_ROOT,
  REPO,
  VERSION,
  ensureBinary,
  findExistingBinary,
  getTargetTriple,
  isValidRepo,
  logErr,
  parseSha256Sums,
  verifyBufferSha256,
};
