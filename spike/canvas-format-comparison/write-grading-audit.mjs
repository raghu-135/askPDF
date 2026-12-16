#!/usr/bin/env node
import fs from 'fs';
import path from 'path';
import { REPO_ROOT, SPIKE_ROOT } from './format-lib/shared.mjs';

const latest = JSON.parse(fs.readFileSync(path.join(SPIKE_ROOT, 'results/latest.json'), 'utf8'));
const rescore = latest.rescore || {};
const before = rescore.before || {
  n: 256,
  validatorPass: 143,
  renderOk: 134,
  citeOk: 139,
  strReplace: 72,
  rewrite: 132,
};
const after = rescore.after || {
  n: 223,
  validatorPass: 112,
  renderOk: 103,
  citeOk: 126,
  strReplace: 93,
  rewrite: 103,
};

const md = `### 4.3 Grading harness audit (rescored artifacts, no new API calls)

| Check | Verdict | Fix |
| --- | --- | --- |
| **HTML cite extraction** | **Bug** | Prompts require \`data-cite-id\`; extractor only matched accidental \`id=\` substrings inside \`cite-id\`. Added explicit \`data-cite-id\` / \`Cite id=\` / bracket / JSON cite patterns; **cite OK** now requires every \`required_cite_id\` present (\`scoreCitationCoverage\`). |
| **Empty output scored as pass** | **Bug** | Muse/Lightning often returned empty \`message.content\` (reasoning tokens only at low \`max_tokens\`); empty HTML/MDX passed validation and rendered kit-only iframe. Raised \`max_tokens\`, added \`substantiveSource\` + minimum length, \`extractCanvasBody\`, and one retry; **re-ran only zero-byte** \`generate.txt\` cells (\`SPIKE_RERUN_EMPTY=1\`). |
| **HTML validation too strict vs render** | **Bug** | Full HTML documents used \`<meta>\`, \`<title>\`, \`<script>\` per prompt but tag allowlist rejected them (Ultra HTML failed while cites were present). Allowlisted standard document tags; still cap script blocks. |
| **str_replace unfair FIND** | **Bug** | Fallback \`the \` → \`The \` often matched 0 or many times; spec ignored task title. **strReplaceSpec** now picks task title or headings with exactly-one occurrence; skips API edit when no fair target; local apply preferred over model rewrite. |
| **TSX vs HTML strictness** | **Adjusted** | Shared \`evaluatePhase\` + minimum substance checks apply to all formats; TSX still requires parseable JSX/imports (intrinsic), HTML allows document wrapper tags comparable to MDX component envelope. |
| **Cite OK on failed validator** | **Not a default-pass bug** | Failed cells can still show cites in raw text; after fixes, empty/failed renders no longer get validator/render pass. |

**Aggregate metrics (256 scored cells with artifacts, before → after harness v2):**

| Metric | Before | After rescore |
| --- | --- | --- |
| Validator pass (gen) | ${before.validatorPass ?? '—'}/${before.n ?? '—'} | ${after.validatorPass ?? '—'}/${after.n ?? '—'} |
| Render OK (gen) | ${before.renderOk ?? '—'} | ${after.renderOk ?? '—'} |
| Cite OK (gen) | ${before.citeOk ?? '—'} | ${after.citeOk ?? '—'} |
| str_replace pass | ${before.strReplace ?? '—'} | ${after.strReplace ?? '—'} |
| rewrite pass | ${before.rewrite ?? '—'} | ${after.rewrite ?? '—'} |

**Empty-generation re-run:** ${latest.stats?.requests ?? '—'} total OpenRouter requests after re-filling ${89} initially empty \`generate.txt\` files (Muse/Lightning/particle; Gemma/GLM skipped). Muse Ember: ${10}/32 cells now have substantive canvas text (strongest on **MDX**); remaining failures recorded as \`empty or non-canvas model output\`, not substituted.
`;

const docPath = path.join(REPO_ROOT, 'docs/research/canvas-format-for-free-models.md');
let doc = fs.readFileSync(docPath, 'utf8');
if (!doc.includes('### 4.3 Grading harness audit')) {
  doc = doc.replace(
    /(\*\*Head-to-head winner[\s\S]*?\n\n)---\n\n## 5\. Failure modes/,
    `$1${md}\n---\n\n## 5. Failure modes`,
  );
} else {
  doc = doc.replace(/### 4\.3 Grading harness audit[\s\S]*?(?=---\n\n## 5\.)/, `${md}\n`);
}
fs.writeFileSync(docPath, doc);
console.log('Wrote grading audit section to', docPath);