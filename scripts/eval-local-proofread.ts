/**
 * eval-local-proofread.ts — Reproducible DEV-48 PoC Evaluation Harness
 *
 * Evaluates LocalProofreader across 4 empirical benchmarks:
 * 1. Existing error_benchmark_corpus.jsonl (600 lines -> dedup audit + per-category P/R/F1)
 * 2. New uncontaminated 40-sentence holdout set (20 errors + 20 tricky clean sentences)
 * 3. 36 Aozora literary works (501,223 chars): rules-only vs rules-bracket-guard
 * 4. ONNX v18 ablation on 720 literary sentences (36 works x 20 sentences) & literary_benchmark_100
 *
 * Strictly local-only, deterministic, bounded stdout.
 */

import * as fs from 'node:fs';
import * as path from 'node:path';
import { pathToFileURL } from 'node:url';
import { LocalProofreader, type ProofreadRuleKey } from '../src/proofread/LocalProofreader.js';
import { SyntacticLinterRules } from '../src/linter/SyntacticLinterRules.js';

export interface HoldoutSample {
  id: string;
  text: string;
  hasError: boolean;
  category: string;
  note: string;
}

export const HOLDOUT_40: HoldoutSample[] = [
  // === 20 Error sentences (unseen patterns + realistic writer mistakes) ===
  { id: 'E01', text: '彼が犬が猫が庭を走り回っているのを見た。', hasError: true, category: 'particle-repetition', note: 'が3回重複' },
  { id: 'E02', text: '窓を扉を鍵を閉めてから部屋を出た。', hasError: true, category: 'particle-repetition', note: 'を3回重複' },
  { id: 'E03', text: '兄の友人の会社の部長の車に乗った。', hasError: true, category: 'particle-repetition', note: 'の4回連続' },
  { id: 'E04', text: '駅で広場でカフェで彼を待ち続けた。', hasError: true, category: 'particle-repetition', note: 'で3回重複' },
  { id: 'E05', text: '私の目標は、毎日走ることで健康になりたい。', hasError: true, category: 'subject-predicate-mismatch', note: '目標は〜なりたい（パターン外ねじれ）' },
  { id: 'E06', text: 'この本の特徴は、初心者でも分かりやすく書いている。', hasError: true, category: 'subject-predicate-mismatch', note: '特徴は〜書いている（パターン外ねじれ）' },
  { id: 'E07', text: '最も重要なことは、諦めずに努力し続けるべきだ。', hasError: true, category: 'subject-predicate-mismatch', note: '重要なことは〜べきだ（パターン外ねじれ）' },
  { id: 'E08', text: '彼女の特技は、ピアノを弾くのが上手だ。', hasError: true, category: 'subject-predicate-mismatch', note: '特技は〜上手だ（パターン外ねじれ）' },
  { id: 'E09', text: '彼の計画は、明日の朝に出発するからです。', hasError: true, category: 'subject-predicate-mismatch', note: '計画は〜からです（既存パターン内）' },
  { id: 'E10', text: 'その提案に反対しないわけではないとは言えない。', hasError: true, category: 'double-negation', note: '多重否定' },
  { id: 'E11', text: '彼の言葉が嘘でないこともないわけではない。', hasError: true, category: 'double-negation', note: '過剰二重否定' },
  { id: 'E12', text: '上司に叱られて、同僚に笑われて、顧客に怒鳴られた。', hasError: true, category: 'consecutive-passive', note: '3連続受身' },
  { id: 'E13', text: '雨に降られて、風に吹かれて、ずぶ濡れにされた。', hasError: true, category: 'consecutive-passive', note: '3連続受身' },
  { id: 'E14', text: '犯人に脅されて、部屋に閉じ込められた。', hasError: true, category: 'consecutive-passive', note: '2連続受身' },
  { id: 'E15', text: '太郎は窓の外を眺めていた。しかし俺は何も言わなかった。', hasError: true, category: 'pov-shift', note: '三人称→一人称ブレ' },
  { id: 'E16', text: '静かな夜だった。彼は深い闇を見つめた。めっちゃ怖かったのだ。', hasError: true, category: 'style-shift', note: '文体急変' },
  { id: 'E17', text: 'こんな早い時間には起きれないよと彼は呟いた。', hasError: true, category: 'ra-nuki', note: 'ら抜き言葉（起きれない）' },
  { id: 'E18', text: '先生がおっしゃられた通りに準備を進めました。', hasError: true, category: 'double-honorific', note: '二重敬語（おっしゃられた）' },
  { id: 'E19', text: '彼は重たい荷物を抱えて、ゆっくりと坂道を登っていった。', hasError: true, category: 'typo-wrong-kanji', note: '坂道を登る（本来は上る、軽微表記）' },
  { id: 'E20', text: '明日の会議は午後三時から開始されます、確認よろしく。', hasError: true, category: 'style-mix', note: '敬体と常体の混在' },

  // === 20 Clean sentences (tricky natural Japanese prose) ===
  { id: 'C01', text: '毎日、日本橋の近くにある小さな店に立ち寄る。', hasError: false, category: 'clean-hiragana-in-word', note: 'にが単語内（日本橋・近くにある・店に）' },
  { id: 'C02', text: '春のはじめ、花びらが風に舞い、はらりと肩に落ちた。', hasError: false, category: 'clean-hiragana-in-word', note: 'は・が・にが単語内に含まれる自然文' },
  { id: 'C03', text: '彼から預かったからすの羽根を、机の引き出しにしまった。', hasError: false, category: 'clean-hiragana-in-word', note: 'からが単語内（からす）' },
  { id: 'C04', text: 'にぎやかな通りに並ぶにれの木の下で、二人で話した。', hasError: false, category: 'clean-hiragana-in-word', note: 'に・でが単語内（にぎやか・にれ・二人で）' },
  { id: 'C05', text: 'はなやかな衣装をはおり、はるばる都へやって来た。', hasError: false, category: 'clean-hiragana-in-word', note: 'はが単語内（はなやか・はおり・はるばる）' },
  { id: 'C06', text: '彼は疲れ果てて倒れたまま、遠く離れた故郷を忘れたように眠った。', hasError: false, category: 'clean-ichidan-verbs', note: '下一段動詞の連続（疲れ・倒れた・離れた・忘れた）' },
  { id: 'C07', text: '雲が晴れて光が流れ、隠れた小道がようやく現れた。', hasError: false, category: 'clean-ichidan-verbs', note: '下一段動詞（晴れて・流れ・隠れた・現れた）' },
  { id: 'C08', text: '古い葉が枯れて落ち、新しい芽が生まれて風が吹いた。', hasError: false, category: 'clean-ichidan-verbs', note: '下一段動詞（枯れて・生まれて）' },
  { id: 'C09', text: '夕日が暮れて辺りが暗くなり、彼は別れた友を思い出した。', hasError: false, category: 'clean-ichidan-verbs', note: '下一段動詞（暮れて・別れた）' },
  { id: 'C10', text: '橋が崩れて川の水が溢れ、道が途切れてしまった。', hasError: false, category: 'clean-ichidan-verbs', note: '下一段動詞（崩れて・途切れて）' },
  { id: 'C11', text: 'その事実は誰にも否定できない。', hasError: false, category: 'clean-idiomatic-negation', note: '自然な慣用表現（否定できない）' },
  { id: 'C12', text: '彼の決断には従わざるを得ない。', hasError: false, category: 'clean-idiomatic-negation', note: '自然な慣用表現（ざるを得ない）' },
  { id: 'C13', text: 'その光景を見て笑わずにはいられなかった。', hasError: false, category: 'clean-idiomatic-negation', note: '自然な慣用表現（ずにはいられない）' },
  { id: 'C14', text: '私が驚いたわけは、扉が開いていたからです。', hasError: false, category: 'clean-reason-sentence', note: '正当な理由構文（わけは〜からです）' },
  { id: 'C15', text: '遅刻した原因は、電車が止まったためです。', hasError: false, category: 'clean-reason-sentence', note: '正当な理由構文（原因は〜ためです）' },
  { id: 'C16', text: '「お前が猫が魚がどうしたって言うんだい」と老人は笑った。', hasError: false, category: 'clean-dialogue', note: '会話文内の口語（括弧あり）' },
  { id: 'C17', text: '「彼は、明日晴れると思ったからです」と少女は答えた。', hasError: false, category: 'clean-dialogue', note: '会話文内の理由回答（括弧あり）' },
  { id: 'C18', text: '「敵に追われて、味方に捨てられたんだよ」と兵士は嘆いた。', hasError: false, category: 'clean-dialogue', note: '会話文内の受身連続（括弧あり）' },
  { id: 'C19', text: '風が吹き、木々が揺れ、鳥が飛び立った。', hasError: false, category: 'clean-parallel-clauses', note: '読点で区切られた自然な並列主語（が3回）' },
  { id: 'C20', text: '彼は静かに本を閉じ、窓の外の雨音をしばらく聞いていた。', hasError: false, category: 'clean-standard', note: '標準的な地の文' },
];

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor((p / 100) * sorted.length));
  return Number(sorted[idx].toFixed(3));
}

export async function runEvaluation(paths: {
  errorCorpusPath: string;
  literaryBenchPath: string;
  aozoraTextsDir: string;
  onnxModelPath: string;
  ortModulePath: string;
  outJsonPath: string;
}) {
  // === 1. Existing error_benchmark_corpus.jsonl audit ===
  const rawErrLines = fs.readFileSync(paths.errorCorpusPath, 'utf-8').trim().split(/\r?\n/);
  const allErrRows = rawErrLines.map((l: string) => JSON.parse(l) as { text: string; has_error: boolean; error_type: string });
  const uniqueMap = new Map<string, { text: string; has_error: boolean; error_type: string; count: number }>();
  for (const r of allErrRows) {
    const key = `${r.error_type}::${r.text}`;
    const existing = uniqueMap.get(key);
    if (existing) existing.count++;
    else uniqueMap.set(key, { ...r, count: 1 });
  }
  const uniqueErrRows = [...uniqueMap.values()];

  const errBenchByCat: Record<string, { rawRows: number; uniqueRows: number; flagged: number; unflagged: number }> = {};
  let ebTP = 0, ebFP = 0, ebTN = 0, ebFN = 0;

  for (const row of uniqueErrRows) {
    if (!errBenchByCat[row.error_type]) {
      errBenchByCat[row.error_type] = { rawRows: 0, uniqueRows: 0, flagged: 0, unflagged: 0 };
    }
    errBenchByCat[row.error_type].rawRows += row.count;
    errBenchByCat[row.error_type].uniqueRows += 1;

    const rep = LocalProofreader.analyzeSync(row.text, { mode: 'rules-only' });
    const flagged = rep.findingCount > 0;
    if (flagged) errBenchByCat[row.error_type].flagged++;
    else errBenchByCat[row.error_type].unflagged++;

    if (row.has_error && flagged) ebTP++;
    else if (row.has_error && !flagged) ebFN++;
    else if (!row.has_error && flagged) ebFP++;
    else ebTN++;
  }

  // === 2. Holdout 40 evaluation (rules-only vs rules-bracket-guard) ===
  const evalHoldout = (mode: 'rules-only' | 'rules-bracket-guard') => {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    const fpList: Array<{ id: string; category: string; rules: string[]; text: string }> = [];
    const fnList: Array<{ id: string; category: string; text: string }> = [];

    for (const s of HOLDOUT_40) {
      const rep = LocalProofreader.analyzeSync(s.text, { mode });
      const flagged = rep.findingCount > 0;
      if (s.hasError && flagged) tp++;
      else if (s.hasError && !flagged) {
        fn++;
        fnList.push({ id: s.id, category: s.category, text: s.text });
      } else if (!s.hasError && flagged) {
        fp++;
        fpList.push({
          id: s.id,
          category: s.category,
          rules: rep.findings.map((f) => f.rule),
          text: s.text,
        });
      } else {
        tn++;
      }
    }
    const precision = tp + fp > 0 ? Number((tp / (tp + fp)).toFixed(4)) : 0;
    const recall = tp + fn > 0 ? Number((tp / (tp + fn)).toFixed(4)) : 0;
    const f1 = precision + recall > 0 ? Number(((2 * precision * recall) / (precision + recall)).toFixed(4)) : 0;
    return { mode, tp, fp, tn, fn, precision, recall, f1, fpList, fnList };
  };

  const holdoutRulesOnly = evalHoldout('rules-only');
  const holdoutBracketGuard = evalHoldout('rules-bracket-guard');

  // === 3. 36 Aozora literary works stress test ===
  const aozoraFiles = fs.readdirSync(paths.aozoraTextsDir).filter((f: string) => f.endsWith('.txt')).sort();
  const aozoraSummary = (mode: 'rules-only' | 'rules-bracket-guard') => {
    let totalChars = 0;
    let totalSentences = 0;
    let totalFindings = 0;
    let totalRawDiags = 0;
    let totalElapsedMs = 0;
    const countsByRule: Record<ProofreadRuleKey, number> = {
      'particle-repetition': 0,
      'subject-predicate-mismatch': 0,
      'double-negation': 0,
      'consecutive-passive': 0,
      other: 0,
    };
    const perWork: Array<{ file: string; chars: number; findings: number; densityPer10k: number; elapsedMs: number }> = [];
    const sampleFindingsByRule: Record<string, Array<{ file: string; message: string; excerpt: string }>> = {
      'particle-repetition': [],
      'subject-predicate-mismatch': [],
      'double-negation': [],
      'consecutive-passive': [],
    };

    for (const file of aozoraFiles) {
      const text = fs.readFileSync(path.join(paths.aozoraTextsDir, file), 'utf-8');
      const rep = LocalProofreader.analyzeSync(text, { mode, maxBytes: 2_000_000 });
      totalChars += rep.charCount;
      totalSentences += rep.sentenceCount;
      totalFindings += rep.findingCount;
      totalRawDiags += rep.rawDiagnosticCount;
      totalElapsedMs += rep.elapsedMs;
      for (const k of Object.keys(countsByRule) as ProofreadRuleKey[]) {
        countsByRule[k] += rep.countsByRule[k];
      }
      perWork.push({
        file,
        chars: rep.charCount,
        findings: rep.findingCount,
        densityPer10k: rep.densityPer10kChars,
        elapsedMs: rep.elapsedMs,
      });
      for (const f of rep.findings) {
        const bucket = sampleFindingsByRule[f.rule];
        if (bucket && bucket.length < 8) {
          bucket.push({ file, message: f.message, excerpt: f.excerpt });
        }
      }
    }

    const densities = perWork.map((w) => w.densityPer10k).sort((a, b) => a - b);
    const maxWork = [...perWork].sort((a, b) => b.densityPer10k - a.densityPer10k)[0];
    const minWork = [...perWork].sort((a, b) => a.densityPer10k - b.densityPer10k)[0];

    return {
      mode,
      worksCount: aozoraFiles.length,
      totalChars,
      totalSentences,
      totalFindings,
      totalRawDiags,
      overallDensityPer10k: Number(((totalFindings / totalChars) * 10000).toFixed(2)),
      medianWorkDensityPer10k: densities[Math.floor(densities.length / 2)],
      minWork,
      maxWork,
      totalElapsedMs: Number(totalElapsedMs.toFixed(2)),
      countsByRule,
      sampleFindingsByRule,
    };
  };

  const aozoraRulesOnly = aozoraSummary('rules-only');
  const aozoraBracketGuard = aozoraSummary('rules-bracket-guard');

  // === 4. ONNX v18 Ablation (720 literary sentences + literary_benchmark_100) ===
  const ort = await import(pathToFileURL(paths.ortModulePath).href);
  const modelBuf = fs.readFileSync(paths.onnxModelPath);
  const session = await ort.InferenceSession.create(modelBuf, { executionProviders: ['wasm'] });

  // 4a. 720 sentences from 36 works (first 20 non-empty sentences per work, evaluated per-work to avoid cross-work bracket bleed)
  const perWorkSamples: string[][] = [];
  const sampleChunks: string[] = [];
  for (const file of aozoraFiles) {
    const text = fs.readFileSync(path.join(paths.aozoraTextsDir, file), 'utf-8');
    const sents = SyntacticLinterRules.splitSentences(text)
      .map((s) => s.sentence.trim())
      .filter((s) => s.length >= 5)
      .slice(0, 20);
    perWorkSamples.push(sents);
    sampleChunks.push(...sents);
  }
  const joined720 = sampleChunks.join('\n');

  const sumCounts = () => ({
    'particle-repetition': 0,
    'subject-predicate-mismatch': 0,
    'double-negation': 0,
    'consecutive-passive': 0,
    other: 0,
  });

  const abRulesCounts = sumCounts();
  const abBracketCounts = sumCounts();
  const abOnnxCounts = sumCounts();
  let abRulesFindings = 0, abRulesMs = 0;
  let abBracketFindings = 0, abBracketMs = 0;
  let abOnnxFindings = 0, abOnnxSkipped = 0, abOnnxMs = 0, abOnnxInfMs = 0;

  for (const sents of perWorkSamples) {
    const chunk = sents.join('\n');
    const r0 = LocalProofreader.analyzeSync(chunk, { mode: 'rules-only', maxBytes: 2_000_000 });
    const r1 = LocalProofreader.analyzeSync(chunk, { mode: 'rules-bracket-guard', maxBytes: 2_000_000 });
    const r2 = await LocalProofreader.analyze(chunk, {
      mode: 'hybrid-onnx-v18',
      onnxSession: session,
      onnxTensorCtor: ort.Tensor,
      maxBytes: 2_000_000,
    });
    abRulesFindings += r0.findingCount;
    abRulesMs += r0.elapsedMs;
    abBracketFindings += r1.findingCount;
    abBracketMs += r1.elapsedMs;
    abOnnxFindings += r2.findingCount;
    abOnnxSkipped += r2.skippedSentences;
    abOnnxMs += r2.elapsedMs;
    abOnnxInfMs += r2.onnxInferenceMs;
    for (const k of Object.keys(abRulesCounts) as ProofreadRuleKey[]) {
      abRulesCounts[k] += r0.countsByRule[k];
      abBracketCounts[k] += r1.countsByRule[k];
      abOnnxCounts[k] += r2.countsByRule[k];
    }
  }

  const abRulesOnly = {
    findingCount: abRulesFindings,
    densityPer10kChars: Number(((abRulesFindings / joined720.length) * 10000).toFixed(2)),
    elapsedMs: Number(abRulesMs.toFixed(3)),
    countsByRule: abRulesCounts,
  };
  const abBracketGuard = {
    findingCount: abBracketFindings,
    densityPer10kChars: Number(((abBracketFindings / joined720.length) * 10000).toFixed(2)),
    elapsedMs: Number(abBracketMs.toFixed(3)),
    countsByRule: abBracketCounts,
  };
  const abOnnx = {
    findingCount: abOnnxFindings,
    skippedSentences: abOnnxSkipped,
    densityPer10kChars: Number(((abOnnxFindings / joined720.length) * 10000).toFixed(2)),
    elapsedMs: Number(abOnnxMs.toFixed(3)),
    onnxInferenceMs: Number(abOnnxInfMs.toFixed(3)),
    countsByRule: abOnnxCounts,
  };

  // Per-sentence ONNX latency measurement on first 100 sentences of joined720
  const perSentLatencies: number[] = [];
  for (const s of sampleChunks.slice(0, 100)) {
    const r = await LocalProofreader.analyze(s, {
      mode: 'hybrid-onnx-v18',
      onnxSession: session,
      onnxTensorCtor: ort.Tensor,
    });
    perSentLatencies.push(r.onnxInferenceMs);
  }

  // 4b. literary_benchmark_100 dialogue skip accuracy (bracket-guard vs hybrid-onnx-v18)
  const bench100Lines = fs.readFileSync(paths.literaryBenchPath, 'utf-8').trim().split(/\r?\n/);
  const bench100 = bench100Lines.map((l: string) => JSON.parse(l) as { id: string; text: string; gold_category: string; expected_modality: string });
  const bench100Stats: Record<string, { total: number; bracketSkipped: number; onnxSkipped: number }> = {};

  for (const b of bench100) {
    if (!bench100Stats[b.gold_category]) {
      bench100Stats[b.gold_category] = { total: 0, bracketSkipped: 0, onnxSkipped: 0 };
    }
    bench100Stats[b.gold_category].total++;
    const masked = b.text.replace(/「[^」]*」|『[^』]*』/g, '').trim();
    if (masked.length === 0 || masked.length < b.text.trim().length * 0.4) {
      bench100Stats[b.gold_category].bracketSkipped++;
    }
    const rOnnx = await LocalProofreader.analyze(b.text, {
      mode: 'hybrid-onnx-v18',
      onnxSession: session,
      onnxTensorCtor: ort.Tensor,
    });
    if (rOnnx.skippedSentences > 0) {
      bench100Stats[b.gold_category].onnxSkipped++;
    }
  }

  await session.release();

  const result = {
    generatedAt: new Date().toISOString(),
    errorBenchmarkAudit: {
      rawTotalRows: allErrRows.length,
      uniqueTotalRows: uniqueErrRows.length,
      duplicationRate: Number((1 - uniqueErrRows.length / allErrRows.length).toFixed(4)),
      uniqueMetrics: {
        tp: ebTP,
        fp: ebFP,
        tn: ebTN,
        fn: ebFN,
        precision: Number((ebTP / (ebTP + ebFP || 1)).toFixed(4)),
        recall: Number((ebTP / (ebTP + ebFN || 1)).toFixed(4)),
      },
      byCategory: errBenchByCat,
    },
    holdout40: {
      rulesOnly: holdoutRulesOnly,
      bracketGuard: holdoutBracketGuard,
    },
    aozora36: {
      rulesOnly: aozoraRulesOnly,
      bracketGuard: aozoraBracketGuard,
    },
    onnxAblation720: {
      sentenceCount: sampleChunks.length,
      charCount: joined720.length,
      rulesOnly: {
        findingCount: abRulesOnly.findingCount,
        densityPer10k: abRulesOnly.densityPer10kChars,
        elapsedMs: abRulesOnly.elapsedMs,
        countsByRule: abRulesOnly.countsByRule,
      },
      bracketGuard: {
        findingCount: abBracketGuard.findingCount,
        densityPer10k: abBracketGuard.densityPer10kChars,
        elapsedMs: abBracketGuard.elapsedMs,
        countsByRule: abBracketGuard.countsByRule,
      },
      hybridOnnxV18: {
        findingCount: abOnnx.findingCount,
        skippedSentences: abOnnx.skippedSentences,
        densityPer10k: abOnnx.densityPer10kChars,
        elapsedMs: abOnnx.elapsedMs,
        onnxInferenceMs: abOnnx.onnxInferenceMs,
        countsByRule: abOnnx.countsByRule,
        perSentenceLatencyMs: {
          p50: percentile(perSentLatencies, 50),
          p95: percentile(perSentLatencies, 95),
          p99: percentile(perSentLatencies, 99),
        },
      },
      bench100ModalitySkip: bench100Stats,
    },
  };

  fs.writeFileSync(paths.outJsonPath, JSON.stringify(result, null, 2), 'utf-8');
  return result;
}
