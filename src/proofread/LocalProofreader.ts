/**
 * LocalProofreader.ts — DEV-48 Narrative-Nano Local Proofreading PoC
 *
 * Design invariants:
 * - Pull-only & deterministic (no background polling, no side effects)
 * - Non-destructive (never mutates input manuscript)
 * - Local-only (zero external network / localhost transmission)
 * - Strict UTF-8 output byte budget (default 8192 bytes)
 */

import type * as ort from 'onnxruntime-web';
import { SyntacticLinterRules, type Diagnostic, type SyntacticLinterOptions } from '../linter/SyntacticLinterRules.js';
import { CharTokenizer } from '../tokenizer/CharTokenizer.js';
import { ContextDisambiguator } from '../model/ContextDisambiguator.js';

export type ProofreadMode = 'rules-only' | 'rules-bracket-guard' | 'hybrid-onnx-v18';

export type ProofreadRuleKey =
  | 'particle-repetition'
  | 'subject-predicate-mismatch'
  | 'double-negation'
  | 'consecutive-passive'
  | 'other';

export interface ProofreadFinding {
  sentenceIndex: number;
  from: number;
  to: number;
  rule: ProofreadRuleKey;
  severity: Diagnostic['severity'];
  message: string;
  excerpt: string;
}

export interface LocalProofreadOptions {
  mode?: ProofreadMode;
  maxBytes?: number;
  excerptRadius?: number;
  linterOptions?: SyntacticLinterOptions;
  /**
   * Required when mode === 'hybrid-onnx-v18'.
   * Caller loads ONNX session from local file/buffer (no network fetch).
   */
  onnxSession?: ort.InferenceSession;
  /**
   * Maximum sequence length fed to ONNX model per sentence (default: 256).
   */
  onnxMaxSeqLen?: number;
  /**
   * Optional Tensor constructor override (defaults to dynamic import of onnxruntime-web).
   */
  onnxTensorCtor?: new (type: 'int64', data: BigInt64Array, dims: number[]) => ort.Tensor;
}

export interface LocalProofreadReport {
  schemaVersion: 'nano/local-proofread/v0';
  mode: ProofreadMode;
  charCount: number;
  sentenceCount: number;
  skippedSentences: number;
  elapsedMs: number;
  onnxInferenceMs: number;
  rawDiagnosticCount: number;
  findingCount: number;
  densityPer10kChars: number;
  countsByRule: Record<ProofreadRuleKey, number>;
  maxBytes: number;
  truncated: boolean;
  includedFindings: number;
  outputBytes: number;
  findings: ProofreadFinding[];
}

export const DEFAULT_MAX_BYTES = 8192;
const DEFAULT_EXCERPT_RADIUS = 16;
const DEFAULT_ONNX_MAX_SEQ_LEN = 256;

const OPEN_TO_CLOSE: Record<string, string> = {
  '「': '」',
  '『': '』',
};

/**
 * Masks Japanese dialogue/quote bracket spans（「...」 and 『...』）with spaces
 * while preserving exact UTF-16 character offsets and newlines.
 */
export function maskBracketedSpans(text: string): { masked: string; maskedCharCount: number } {
  if (!text) return { masked: '', maskedCharCount: 0 };

  const chars = Array.from(text);
  const stack: string[] = [];
  let maskedCharCount = 0;

  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i];
    if (OPEN_TO_CLOSE[ch]) {
      stack.push(OPEN_TO_CLOSE[ch]);
      chars[i] = ' ';
      maskedCharCount++;
      continue;
    }
    if (stack.length > 0) {
      if (ch === stack[stack.length - 1]) {
        stack.pop();
        chars[i] = ' ';
        maskedCharCount++;
      } else if (ch === '\n' || ch === '\r') {
        // Keep line breaks so sentence splitting offsets remain aligned.
      } else {
        chars[i] = ' ';
        maskedCharCount++;
      }
    }
  }

  return { masked: chars.join(''), maskedCharCount };
}

function classifyRule(source?: string): ProofreadRuleKey {
  if (!source) return 'other';
  if (source.includes('particle-repetition')) return 'particle-repetition';
  if (source.includes('subject-predicate-mismatch')) return 'subject-predicate-mismatch';
  if (source.includes('double-negation')) return 'double-negation';
  if (source.includes('consecutive-passive')) return 'consecutive-passive';
  return 'other';
}

function makeExcerpt(text: string, from: number, to: number, radius: number): string {
  const start = Math.max(0, from - radius);
  const end = Math.min(text.length, to + radius);
  return text.slice(start, end).replace(/[\r\n]+/g, ' ');
}

/**
 * Collapses multiple Diagnostics emitted for the same (sentenceIndex, rule)
 * into one representative finding so particle repetition (3 diagnostics for 1 sentence)
 * is counted once per rule per sentence.
 */
function deduplicateSentenceDiagnostics(
  sentenceIndex: number,
  diagnostics: Diagnostic[],
  fullText: string,
  excerptRadius: number
): ProofreadFinding[] {
  const seen = new Set<string>();
  const out: ProofreadFinding[] = [];

  for (const d of diagnostics) {
    const rule = classifyRule(d.source);
    const key = `${sentenceIndex}:${rule}:${d.message}`;
    if (seen.has(key)) continue;
    seen.add(key);

    out.push({
      sentenceIndex,
      from: d.from,
      to: d.to,
      rule,
      severity: d.severity,
      message: d.message,
      excerpt: makeExcerpt(fullText, d.from, d.to, excerptRadius),
    });
  }

  return out;
}

/**
 * Runs ONNX v18 token_modality inference on a single sentence and returns
 * whether the sentence should be skipped as dialogue (1) or citation (3).
 */
async function shouldSkipSentenceByOnnx(
  sentence: string,
  session: ort.InferenceSession,
  tokenizer: CharTokenizer,
  maxSeqLen: number,
  onnxTensorCtor?: new (type: 'int64', data: BigInt64Array, dims: number[]) => ort.Tensor
): Promise<{ skip: boolean; dominantClass: number; inferenceMs: number }> {
  const trimmed = sentence.trim();
  if (!trimmed) return { skip: true, dominantClass: 0, inferenceMs: 0 };

  const t0 = performance.now();
  const encoded = tokenizer.encode(trimmed, { addBos: false, addEos: false }).tokens;
  const seqLen = Math.min(encoded.length, maxSeqLen);
  if (seqLen === 0) {
    return { skip: true, dominantClass: 0, inferenceMs: performance.now() - t0 };
  }

  const inputIds = new BigInt64Array(seqLen);
  for (let i = 0; i < seqLen; i++) {
    inputIds[i] = BigInt(encoded[i]);
  }

  const TensorCtor = onnxTensorCtor ?? (await import('onnxruntime-web')).Tensor;
  const res = await session.run({
    input_ids: new TensorCtor('int64', inputIds, [1, seqLen]),
  });

  const modTensor = res.token_modality ?? res.modality;
  const modData = modTensor.data as Float32Array;
  const numClasses = modTensor.dims[modTensor.dims.length - 1] || 4;

  const rawClasses: number[] = new Array(seqLen);
  for (let i = 0; i < seqLen; i++) {
    let maxVal = -Infinity;
    let maxIdx = 0;
    for (let c = 0; c < numClasses; c++) {
      const v = modData[i * numClasses + c];
      if (v > maxVal) {
        maxVal = v;
        maxIdx = c;
      }
    }
    rawClasses[i] = maxIdx;
  }

  const snippet = trimmed.slice(0, seqLen);
  const refined = ContextDisambiguator.refine(snippet, rawClasses);
  const counts = [0, 0, 0, 0];
  for (const c of refined) {
    if (c >= 0 && c < 4) counts[c]++;
  }

  let dominantClass = 0;
  for (let c = 1; c < 4; c++) {
    if (counts[c] > counts[dominantClass]) dominantClass = c;
  }

  const inferenceMs = performance.now() - t0;
  // Skip when majority of tokens are Dialogue (1) or Citation (3)
  const skip = dominantClass === 1 || dominantClass === 3;
  return { skip, dominantClass, inferenceMs };
}

/**
 * Serializes a LocalProofreadReport to JSON strictly within `maxBytes` UTF-8 bytes.
 * Never mutates the caller's findings array.
 */
export function serializeReportWithByteLimit(
  report: LocalProofreadReport,
  maxBytes: number = report.maxBytes
): { json: string; report: LocalProofreadReport } {
  const safeMax = Math.max(256, Math.floor(maxBytes));
  const base: LocalProofreadReport = {
    ...report,
    maxBytes: safeMax,
    findings: [...report.findings],
    includedFindings: report.findings.length,
    truncated: false,
    outputBytes: 0,
  };

  const measure = (r: LocalProofreadReport): { json: string; bytes: number } => {
    const json = JSON.stringify(r);
    return { json, bytes: Buffer.byteLength(json, 'utf8') };
  };

  // Binary search maximum number of findings that fit within safeMax bytes
  let full = measure({ ...base, outputBytes: 0 });
  full = measure({ ...base, outputBytes: full.bytes });
  if (full.bytes <= safeMax) {
    const finalized: LocalProofreadReport = { ...base, outputBytes: full.bytes };
    return { json: JSON.stringify(finalized), report: finalized };
  }

  let lo = 0;
  let hi = report.findings.length;
  let bestCount = 0;

  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    const candidate: LocalProofreadReport = {
      ...base,
      findings: report.findings.slice(0, mid),
      includedFindings: mid,
      truncated: mid < report.findings.length,
      outputBytes: safeMax,
    };
    const { bytes } = measure(candidate);
    if (bytes <= safeMax) {
      bestCount = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }

  const trimmed: LocalProofreadReport = {
    ...base,
    findings: report.findings.slice(0, bestCount),
    includedFindings: bestCount,
    truncated: bestCount < report.findings.length,
    outputBytes: 0,
  };
  const pass1 = measure(trimmed);
  trimmed.outputBytes = pass1.bytes;
  let pass2 = measure(trimmed);
  while (pass2.bytes > safeMax && trimmed.findings.length > 0) {
    trimmed.findings.pop();
    trimmed.includedFindings = trimmed.findings.length;
    trimmed.truncated = true;
    trimmed.outputBytes = 0;
    const p = measure(trimmed);
    trimmed.outputBytes = p.bytes;
    pass2 = measure(trimmed);
  }
  trimmed.outputBytes = pass2.bytes;

  return { json: pass2.json, report: trimmed };
}

export class LocalProofreader {
  /**
   * Synchronous deterministic local proofreading (modes: 'rules-only' | 'rules-bracket-guard').
   */
  public static analyzeSync(
    text: string,
    options: Omit<LocalProofreadOptions, 'mode'> & { mode?: 'rules-only' | 'rules-bracket-guard' } = {}
  ): LocalProofreadReport {
    const mode = options.mode ?? 'rules-bracket-guard';
    const maxBytes = options.maxBytes ?? DEFAULT_MAX_BYTES;
    const excerptRadius = options.excerptRadius ?? DEFAULT_EXCERPT_RADIUS;
    const t0 = performance.now();

    const inspectionText = mode === 'rules-bracket-guard' ? maskBracketedSpans(text).masked : text;
    const sentences = SyntacticLinterRules.splitSentences(inspectionText);

    const countsByRule: Record<ProofreadRuleKey, number> = {
      'particle-repetition': 0,
      'subject-predicate-mismatch': 0,
      'double-negation': 0,
      'consecutive-passive': 0,
      other: 0,
    };

    const allFindings: ProofreadFinding[] = [];
    let rawDiagnosticCount = 0;
    let skippedSentences = 0;

    for (let i = 0; i < sentences.length; i++) {
      const sent = sentences[i];
      if (!sent.sentence.trim()) {
        skippedSentences++;
        continue;
      }

      const diags = SyntacticLinterRules.analyze(sent.sentence, options.linterOptions);
      rawDiagnosticCount += diags.length;

      const shifted = diags.map((d) => ({
        ...d,
        from: d.from + sent.from,
        to: d.to + sent.from,
      }));
      const deduped = deduplicateSentenceDiagnostics(i, shifted, text, excerptRadius);
      for (const f of deduped) {
        countsByRule[f.rule]++;
        allFindings.push(f);
      }
    }

    const elapsedMs = Number((performance.now() - t0).toFixed(3));
    const charCount = text.length;
    const densityPer10kChars =
      charCount > 0 ? Number(((allFindings.length / charCount) * 10000).toFixed(2)) : 0;

    const rawReport: LocalProofreadReport = {
      schemaVersion: 'nano/local-proofread/v0',
      mode,
      charCount,
      sentenceCount: sentences.length,
      skippedSentences,
      elapsedMs,
      onnxInferenceMs: 0,
      rawDiagnosticCount,
      findingCount: allFindings.length,
      densityPer10kChars,
      countsByRule,
      maxBytes,
      truncated: false,
      includedFindings: allFindings.length,
      outputBytes: 0,
      findings: allFindings,
    };

    return serializeReportWithByteLimit(rawReport, maxBytes).report;
  }

  /**
   * Asynchronous local proofreading supporting all 3 modes including 'hybrid-onnx-v18'.
   */
  public static async analyze(
    text: string,
    options: LocalProofreadOptions = {}
  ): Promise<LocalProofreadReport> {
    const mode = options.mode ?? 'rules-bracket-guard';
    if (mode !== 'hybrid-onnx-v18') {
      return LocalProofreader.analyzeSync(text, {
        ...options,
        mode,
      });
    }

    if (!options.onnxSession) {
      throw new Error('hybrid-onnx-v18 mode requires options.onnxSession');
    }

    const maxBytes = options.maxBytes ?? DEFAULT_MAX_BYTES;
    const excerptRadius = options.excerptRadius ?? DEFAULT_EXCERPT_RADIUS;
    const maxSeqLen = options.onnxMaxSeqLen ?? DEFAULT_ONNX_MAX_SEQ_LEN;
    const tokenizer = new CharTokenizer();
    const t0 = performance.now();

    const sentences = SyntacticLinterRules.splitSentences(text);
    const countsByRule: Record<ProofreadRuleKey, number> = {
      'particle-repetition': 0,
      'subject-predicate-mismatch': 0,
      'double-negation': 0,
      'consecutive-passive': 0,
      other: 0,
    };

    const allFindings: ProofreadFinding[] = [];
    let rawDiagnosticCount = 0;
    let skippedSentences = 0;
    let onnxInferenceMs = 0;

    for (let i = 0; i < sentences.length; i++) {
      const sent = sentences[i];
      const mod = await shouldSkipSentenceByOnnx(
        sent.sentence,
        options.onnxSession,
        tokenizer,
        maxSeqLen,
        options.onnxTensorCtor
      );
      onnxInferenceMs += mod.inferenceMs;

      if (mod.skip) {
        skippedSentences++;
        continue;
      }

      const diags = SyntacticLinterRules.analyze(sent.sentence, options.linterOptions);
      rawDiagnosticCount += diags.length;

      const shifted = diags.map((d) => ({
        ...d,
        from: d.from + sent.from,
        to: d.to + sent.from,
      }));
      const deduped = deduplicateSentenceDiagnostics(i, shifted, text, excerptRadius);
      for (const f of deduped) {
        countsByRule[f.rule]++;
        allFindings.push(f);
      }
    }

    const elapsedMs = Number((performance.now() - t0).toFixed(3));
    const charCount = text.length;
    const densityPer10kChars =
      charCount > 0 ? Number(((allFindings.length / charCount) * 10000).toFixed(2)) : 0;

    const rawReport: LocalProofreadReport = {
      schemaVersion: 'nano/local-proofread/v0',
      mode,
      charCount,
      sentenceCount: sentences.length,
      skippedSentences,
      elapsedMs,
      onnxInferenceMs: Number(onnxInferenceMs.toFixed(3)),
      rawDiagnosticCount,
      findingCount: allFindings.length,
      densityPer10kChars,
      countsByRule,
      maxBytes,
      truncated: false,
      includedFindings: allFindings.length,
      outputBytes: 0,
      findings: allFindings,
    };

    return serializeReportWithByteLimit(rawReport, maxBytes).report;
  }
}
