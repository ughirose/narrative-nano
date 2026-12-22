import { describe, it, expect } from 'vitest';
import {
  LocalProofreader,
  maskBracketedSpans,
  serializeReportWithByteLimit,
  DEFAULT_MAX_BYTES,
} from '../proofread/LocalProofreader.js';

describe('LocalProofreader (DEV-48 PoC)', () => {
  it('masks bracketed dialogue spans while preserving UTF-16 length and newlines', () => {
    const text = '彼は言った。\n「彼が猫が魚が好きだと言った」\n外は静かだった。';
    const { masked, maskedCharCount } = maskBracketedSpans(text);

    expect(masked.length).toBe(text.length);
    expect(masked.indexOf('外は静かだった。')).toBe(text.indexOf('外は静かだった。'));
    expect(maskedCharCount).toBe('「彼が猫が魚が好きだと言った」'.length);
    expect(masked.includes('魚')).toBe(false);
  });

  it('suppresses dialogue false alarms in rules-bracket-guard compared to rules-only', () => {
    const text = '「彼が猫が魚が好きだと言った。」と少年は笑った。外は静かだった。';
    const rulesOnly = LocalProofreader.analyzeSync(text, { mode: 'rules-only' });
    const bracketGuard = LocalProofreader.analyzeSync(text, { mode: 'rules-bracket-guard' });

    expect(rulesOnly.findingCount).toBeGreaterThanOrEqual(1);
    expect(bracketGuard.findingCount).toBe(0);
  });

  it('is strictly deterministic across repeated invocations', () => {
    const text =
      '私の友達の犬の家の庭。彼は、明日晴れると良いなと思ったからです。敵に城を奪われて、味方が皆殺害された。';
    const r1 = LocalProofreader.analyzeSync(text, { mode: 'rules-only' });
    const r2 = LocalProofreader.analyzeSync(text, { mode: 'rules-only' });

    expect({ ...r1, elapsedMs: 0 }).toEqual({ ...r2, elapsedMs: 0 });
    expect(r1.countsByRule['particle-repetition']).toBe(1);
    expect(r1.countsByRule['subject-predicate-mismatch']).toBe(1);
    expect(r1.countsByRule['consecutive-passive']).toBe(1);
  });

  it('enforces maxBytes UTF-8 limit and sets truncated=true when exceeded', () => {
    const repeated = '彼が猫が魚が好きだと言った。'.repeat(60);
    const report = LocalProofreader.analyzeSync(repeated, {
      mode: 'rules-only',
      maxBytes: 1024,
    });

    const serialized = serializeReportWithByteLimit(report, 1024);
    expect(Buffer.byteLength(serialized.json, 'utf8')).toBeLessThanOrEqual(1024);
    expect(report.truncated).toBe(true);
    expect(report.includedFindings).toBeLessThan(report.findingCount);
    expect(report.outputBytes).toBeLessThanOrEqual(1024);
  });

  it('handles empty, whitespace, and malformed bracket inputs safely without crashing', () => {
    for (const edge of ['', '   \n\n\t', '「閉じない括弧が続く文ががが', '」だけがある文。']) {
      const r = LocalProofreader.analyzeSync(edge, { mode: 'rules-bracket-guard' });
      expect(r.schemaVersion).toBe('nano/local-proofread/v0');
      expect(r.outputBytes).toBeLessThanOrEqual(DEFAULT_MAX_BYTES);
    }
  });

  it('throws clear error when hybrid-onnx-v18 is invoked without onnxSession', async () => {
    await expect(
      LocalProofreader.analyze('テスト文です。', { mode: 'hybrid-onnx-v18' })
    ).rejects.toThrow(/onnxSession/);
  });
});
