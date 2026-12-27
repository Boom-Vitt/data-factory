'use strict';

const { ensureBinary, logErr } = require('./binary');

(async () => {
  if (process.env.PANYAFORGE_SKIP_POSTINSTALL === '1') {
    return;
  }
  try {
    const bin = await ensureBinary({ quiet: true, allowCargoFallback: false });
    if (bin) {
      logErr(`Native binary ready: ${bin}`);
    }
  } catch {
    // Never fail npm install if offline or release asset is not published yet;
    // bin/panyaforge.js will resolve or download on first invocation.
  }
})();
