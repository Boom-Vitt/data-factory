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
const VERSION = PKG.version || '0.6.0';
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
    const rawName = match[2].trim().replace(/^\.\//, '');
    if (!rawName || rawName.includes('/') || rawName.includes('\\') || rawName.includes('..')) {
      continue;
    }
    map.set(rawName, hash);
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

function isSafeArchiveEntry(entryPath) {
  if (typeof entryPath !== 'string') return false;
  const trimmed = entryPath.trim();
  if (!trimmed) return false;
  if (/[\x00-\x1f\x7f]/.test(trimmed)) return false;
  if (trimmed.startsWith('/') || trimmed.startsWith('\\') || /^[A-Za-z]:/.test(trimmed)) {
    return false;
  }
  const normalized = trimmed.replace(/\\/g, '/');
  const segments = normalized.split('/');
  if (segments.some((seg) => seg === '..')) return false;
  return true;
}

function validateTarVerboseListing(verboseOutput) {
  if (typeof verboseOutput !== 'string') return false;
  const lines = verboseOutput
    .split(/\r?\n/)
    .map((line) => line.trimEnd())
    .filter((line) => line.length > 0);
  if (lines.length === 0) return false;
  for (const line of lines) {
    // Only allow regular files (-) and directories (d); reject symlinks (l), hardlinks (h), devices, etc.
    const modeChar = line[0];
    if (modeChar !== '-' && modeChar !== 'd') {
      return false;
    }
  }
  return true;
}

function validateTarEntries(listOutput) {
  if (typeof listOutput !== 'string') return false;
  const entries = listOutput
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (entries.length === 0) return false;
  return entries.every(isSafeArchiveEntry);
}

function validateTarArchive(archivePath) {
  const listRes = spawnSync('tar', ['-tzf', archivePath], { stdio: 'pipe', encoding: 'utf8' });
  if (listRes.status !== 0 || !validateTarEntries(listRes.stdout)) {
    return false;
  }
  const verboseRes = spawnSync('tar', ['-tvzf', archivePath], { stdio: 'pipe', encoding: 'utf8' });
  if (verboseRes.status !== 0 || !validateTarVerboseListing(verboseRes.stdout)) {
    return false;
  }
  return true;
}

function validateZipBuffer(buf) {
  if (!Buffer.isBuffer(buf) || buf.length < 22) return false;
  // Locate End of Central Directory (EOCD) signature 0x06054b50 from end of buffer.
  const minOffset = Math.max(0, buf.length - 65557);
  let eocdOffset = -1;
  for (let i = buf.length - 22; i >= minOffset; i -= 1) {
    if (buf.readUInt32LE(i) === 0x06054b50) {
      eocdOffset = i;
      break;
    }
  }
  if (eocdOffset < 0) return false;
  const entryCount = buf.readUInt16LE(eocdOffset + 10);
  const cdSize = buf.readUInt32LE(eocdOffset + 12);
  const cdOffset = buf.readUInt32LE(eocdOffset + 16);
  if (entryCount === 0 || cdOffset + cdSize > buf.length) return false;

  let offset = cdOffset;
  for (let i = 0; i < entryCount; i += 1) {
    if (offset + 46 > buf.length || buf.readUInt32LE(offset) !== 0x02014b50) {
      return false;
    }
    const nameLen = buf.readUInt16LE(offset + 28);
    const extraLen = buf.readUInt16LE(offset + 30);
    const commentLen = buf.readUInt16LE(offset + 32);
    const extAttr = buf.readUInt32LE(offset + 38);
    if (offset + 46 + nameLen + extraLen + commentLen > buf.length) {
      return false;
    }
    const unixMode = (extAttr >>> 16) & 0o170000;
    // Reject Unix symlinks inside zip archives.
    if (unixMode === 0o120000) return false;
    const name = buf.subarray(offset + 46, offset + 46 + nameLen).toString('utf8');
    if (!isSafeArchiveEntry(name)) return false;
    offset += 46 + nameLen + extraLen + commentLen;
  }
  return true;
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

async function downloadPrebuiltBinary(destPath, opts = {}) {
  const target = opts.target !== undefined ? opts.target : getTargetTriple();
  const repo = opts.repo !== undefined ? String(opts.repo).trim() : REPO;
  const version = opts.version !== undefined ? String(opts.version).trim() : VERSION;
  const fetchImpl = opts.fetchImpl || globalThis.fetch;
  const isWin = opts.isWin !== undefined ? Boolean(opts.isWin) : IS_WIN;
  const binName = opts.binName || (isWin ? 'panyaforge.exe' : 'panyaforge');

  if (!target) return null;
  if (!isValidRepo(repo)) {
    logErr(`Refusing download: invalid PANYAFORGE_REPO value ${JSON.stringify(repo)}.`);
    return null;
  }
  const ext = isWin ? 'zip' : 'tar.gz';
  const assetName = `panyaforge-${target}.${ext}`;
  const releaseBase = `https://github.com/${repo}/releases/download/v${version}`;
  const archiveUrl = `${releaseBase}/${assetName}`;
  const sumsUrl = `${releaseBase}/SHA256SUMS.txt`;

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'panyaforge-dl-'));
  try {
    let sumsRes;
    try {
      sumsRes = await fetchImpl(sumsUrl, { redirect: 'follow' });
    } catch {
      return null;
    }
    if (!sumsRes || !sumsRes.ok) {
      logErr(`Refusing unverified binary download: SHA256SUMS.txt unavailable for v${version}.`);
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
      res = await fetchImpl(archiveUrl, { redirect: 'follow' });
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

    // Pre-validate archive entries BEFORE extraction to block tar-slip / zip-slip and symlink escapes.
    if (isWin) {
      if (!validateZipBuffer(buf)) {
        logErr(`Refusing unsafe zip archive for ${assetName} (path traversal or symlink entry detected).`);
        return null;
      }
    } else if (!validateTarArchive(archivePath)) {
      logErr(`Refusing unsafe tar archive for ${assetName} (path traversal or symlink entry detected).`);
      return null;
    }

    const extractDir = path.join(tmpDir, 'out');
    fs.mkdirSync(extractDir, { recursive: true });
    const extract = isWin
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

    const extractedBin = findBinaryRecursive(extractDir, binName);
    if (!extractedBin) return null;

    // Defense-in-depth: also verify extracted binary realpath stays inside extractDir.
    const extractReal = fs.realpathSync(extractDir);
    const binReal = fs.realpathSync(extractedBin);
    const rel = path.relative(extractReal, binReal);
    if (!rel || rel.startsWith('..') || path.isAbsolute(rel)) {
      logErr('Refusing extracted binary outside extraction directory.');
      return null;
    }

    fs.mkdirSync(path.dirname(destPath), { recursive: true });
    fs.copyFileSync(binReal, destPath);
    if (!isWin) fs.chmodSync(destPath, 0o755);
    return destPath;
  } finally {
    try {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    } catch {
      // Ignore temp cleanup failures.
    }
  }
}

function findBinaryRecursive(dir, binName = BIN_NAME) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.isSymbolicLink()) continue;
    const full = path.join(dir, entry.name);
    if (entry.isFile() && entry.name === binName) return full;
    if (entry.isDirectory()) {
      const nested = findBinaryRecursive(full, binName);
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
  downloadPrebuiltBinary,
  ensureBinary,
  findExistingBinary,
  getTargetTriple,
  isSafeArchiveEntry,
  isValidRepo,
  logErr,
  parseSha256Sums,
  validateTarArchive,
  validateTarEntries,
  validateTarVerboseListing,
  validateZipBuffer,
  verifyBufferSha256,
};
