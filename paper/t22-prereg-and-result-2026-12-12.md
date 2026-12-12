# T22 PREREG — второй架构 (Llama-3.2-1B), 12.12.2026 12:30 MSK

Команда Кости: «T22 (Llama): гони. Это последний тест. Он нужен для статьи.» (12:28 MSK).
Предрегистрация ДО получения любых цифр (этот коммит). Формулы не раскрываются.

## Вопрос
Повторяется ли вердикт T21 (dense-KV площадка, равные истинные eff-биты) на второй,
архитектурно отличной dense-модели: Llama-3.2-1B (32 слоя, GQA 32Q/8KV, head_dim 128,
k/v_proj out=1024) против Qwen2.5-1.5B (28 слоёв, kv 256). Кросс-архитектурная
общность §4 в6.

## Дизайн (идентичен T21, предрег. 83f3b82)
- Тот же сторонний харнесс t21_kivi_residual.py, без изменений;
- Модель: D:\ЛИСА\models\llama32-1b (unsloth-зеркало Llama-3.2-1B, safetensors);
- Калибровка WikiText-2 train, суд на непересекающемся test, 12×512 окон, fp32 CPU, Гибрид;
- Кодексы/сетки: kivi_rw bits 2,3,4,6 (истинный combined eff = bits+1.5, W=32 K-only
  начислено) и pca_wf bits 3,4,5,6,7,8 (eff=биты; >10 не гонять — bmax харнесса);
- Sanity: identity-hook PPL == baseline до печатаемых знаков; nan/краш ≠ вердикт;
- Сравнения ТОЛЬКО внутри этого прогона (baseline отличается от T21 по построению);
- Вердикт описательный: направление T21-результата (kivi_rw выигрывает eff≥4.5,
  pca_wf выигрывает низкие биты, плато pca_wf на высоких) + величина расхождений.

## Артефакты
Площадка: hibrid C:\Users\Public\t22\ (скрипт, wikitext raw, t22run.ps1, задачи t22a/t22b).
Выход: t22_kivi_rw.json, t22_pca_wf.json, логи → HP evidence/t22/.

## RESULT (12:32 MSK, within pre-reg design; identity gate passed 14.6989==14.6989)
Baseline 14.6989. kivi_rw true eff 3.5/4.5/5.5/7.5 → +41.560/+3.740/+1.006/+0.037.
pca_wf eff 3/4/5/6/7/8 → +73.011/+40.881/+32.193/+30.993/+30.888/+31.039.
Verdict: NEGATIVE REPLICATION — windowed KIVI-class baseline better at every paired budget;
allocation codec DEAD (>10%) at all budgets on the Llama raw-projection site; plateau persists
to 8 bits (structural, not bit-resolution). Windowed baseline is architecture-stable
(Qwen T21 +2.60/+0.61/-0.00 vs Llama +3.74/+1.01/+0.04 at same true budgets).
Site-specificity of allocation verdicts is the honest conclusion; integrated into v6 §2/§3/§4/§7.
