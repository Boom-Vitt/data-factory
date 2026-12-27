#!/usr/bin/env node
'use strict';

const { spawn } = require('child_process');
const { ensureBinary, logErr, REPO } = require('../scripts/binary');

(async () => {
  const args = process.argv.slice(2);
  const isMcpStdio = args[0] === 'mcp';

  const bin = await ensureBinary({ quiet: isMcpStdio, allowCargoFallback: !isMcpStdio });
  if (!bin) {
    logErr('Could not find or download the native `panyaforge` binary.');
    logErr('Install with 1 command:');
    logErr(`  macOS/Linux: curl -fsSL https://raw.githubusercontent.com/${REPO}/main/install.sh | sh`);
    logErr(`  Windows:     irm https://raw.githubusercontent.com/${REPO}/main/install.ps1 | iex`);
    logErr(`  From Rust:   cargo install --git https://github.com/${REPO}.git`);
    process.exit(1);
  }

  const child = spawn(bin, args, { stdio: 'inherit' });

  const forwardSignal = (sig) => {
    try {
      child.kill(sig);
    } catch {
      // Ignore if child already exited.
    }
  };
  process.on('SIGINT', () => forwardSignal('SIGINT'));
  process.on('SIGTERM', () => forwardSignal('SIGTERM'));

  child.on('error', (err) => {
    logErr(`Failed to launch ${bin}: ${err.message}`);
    process.exit(1);
  });

  child.on('exit', (code, signal) => {
    if (signal) {
      process.kill(process.pid, signal);
    } else {
      process.exit(code === null ? 1 : code);
    }
  });
})();
