import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startServers } from './server.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const servers = await startServers();

const child = spawn(
  'npx',
  ['playwright', 'test', '--config', 'playwright.config.mjs'],
  {
    cwd: __dirname,
    stdio: 'inherit',
    env: {
      ...process.env,
      SPIKE_PARENT_URL: servers.parentUrl,
    },
  },
);

child.on('exit', (code) => {
  servers.close();
  process.exit(code ?? 1);
});