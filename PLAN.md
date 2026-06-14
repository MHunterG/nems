# PLAN — Neural-Guided EML Search

Живой план проекта. Источник истины по тому, **что мы делаем дальше** и **почему именно так**. Ретроспектива и diff между сессиями — в [PROGRESS.md](PROGRESS.md).

## 0. Key finding — Pure-EML encoding ceiling for general LLM (2026-05-07)

**Зафиксированный результат, не гипотеза.** Sonnet 4.6 как policy в pure-EML грамматике (vocab `{1, x, y, E}`) не может корректно энкодить деревья с K≥17 даже при structural feedback по 4 round-у refinement.

Что мы испытали и что получилось:
* Token-level policy (LLMPolicy v2 с tool-use, batched=16): 0/9 на MEDIUM tier (Sonnet evaluated 48 trees / 5min vs uniform's 929 trees / 3s — throughput-bottlenecked даже при правильных предсказаниях).
* Tree-proposal mode + best prompt (`G_worked`, K=11 Subtract): нашёл `1 1 x E 1 E E y 1 E E` (K=11) = `EML(ln(x), exp(y))` = `x − y` — **первая реальная победа над uniform** на pure-EML grammar. 4/10 копий одного дерева, не 4 разных.
* Iterative refinement с per-candidate structural feedback (Times + Divide, K=17): hard_ceiling в обоих случаях. Times — mechanical chaos (Sonnet выдал 10 идентичных копий broken-tree в round 1, retreat в trivial K=3-7 в round 2). Divide — semantic plateau (distance=1.15 на round 1, потом 4.0 на round 3 — feedback запутывает).

Корень проблемы — **encoding gap, не strategy gap.** Sonnet знает что `x − y = exp(ln(a)) − ln(exp(b))` (комментарии в pilot подтверждают), но не имеет precise mental model EML stack-machine algebra на глубине 17+ — путает `EML(ln(a), ln(b))` (что даёт `a − ln(ln(b))`) с `EML(ln(a), exp(b))` (правильно `a − b`). Никакое количество prompt iterations это не пробивает в general LLM.

**Это не приговор EML.** Это приговор подходу "general-purpose LLM как policy в узкой formal грамматике без training". См. §6 ниже про distilled-transformer hypothesis.

## 1. Цель — переформулирована

После encoding-ceiling finding scope честно делится на два параллельных трека:

### Трек A — Practical (приоритет, активный)
Symbolic regression на **EML-augmented vocabulary** (= автор'ский Profile B/C из rust autogen search). Vocab расширяется: `{1, x, y, +, −, ×, /, exp, ln, E, …}`. EML остаётся **частью** языка, но уже не единственным connector-ом.
* **Минимум.** Побить uniform с extended vocab на HARD tier (sigmoid, tanh, gaussian, softplus) — там где K≤25 в extended, но uniform exhausted.
* **Цель.** ≥40% success на HARD при $5-10 LLM budget.
* **Стретч.** Найти 1-2 ML-feature формулы (z-score, log-ratio в нетривиальной комбинации) на ML tier.

### Трек B — Theoretical (отложено, документировано)
Pure-EML грамматика `{1, x, y, E}` остаётся unique angle проекта. Hypothesis: маленький **fine-tuned transformer** на корпусе известных pure-EML деревьев может преодолеть encoding ceiling через специализированный mental model EML algebra. Эта работа невозможна с general LLM (что мы доказали), но возможна с targeted distillation. Это путь к **публикуемой** научной contribution.

## 2. Алгоритм (актуальная версия — track A, extended vocab)

```
search(target, policy, max_depth=7, max_size=31, timeout=7200, beam=10000):
    queue = PriorityQueue()
    seen_partial = set()         # tuple-of-subtree-signatures
    seen_complete = set()         # complete-tree signatures
    sig_cache = {}                # node → signature, per-search memo
    queue.push((empty_state, log_prob=0))

    while queue and time < timeout:
        state = queue.pop()
        if state.is_complete:
            sig = signature(state.tree)
            if sig not in seen_complete:
                seen_complete.add(sig)
                if quick_check(state.tree, target):       # 10 points
                    if full_check(state.tree, target):    # full dataset
                        return state.tree                 # exact match
        if state.size >= max_size: continue

        for token, p in policy.next_token_probs(state):    # batched + cached
            new_state = state.extend(token, log p)
            if new_state.size > max_size: continue
            if new_state.deepest > max_depth: continue
            if new_state.sig_tuple in seen_partial: continue
            seen_partial.add(new_state.sig_tuple)

            priority = -new_state.log_prob / size**0.7    # length-norm
            queue.push(new_state, priority)

        if len(queue) > 2*beam: queue = top_k(beam)

    return best_so_far                                     # anytime
```

**Ключевые design decisions** (зафиксированы в коде):

* **Numeric-only canonicalization.** Дерево хешируется по `(round(re*1e10), round(im*1e10))` на 4-6 трансцендентных пробах (γ ≈ 0.577, A ≈ 1.282 + другие). Без syntactic rewriting. Schanuel-conjecture justifies non-collision.
* **State-of-stack representation.** Partial state = кортеж завершённых subtrees. RPN-парсер однозначен → один путь к каждой syntactic форме; дедуп нужен только семантический.
* **Length-normalized priority.** `α=0.7`. Без этого cumulative log-prob систематически предпочитает короткие деревья и поиск не доходит до глубины 6+.
* **Two-stage numeric check.** 10 точек как фильтр (отсев 99%+) → full MSE на полном датасете для прошедших.
* **Anytime + beam pruning.** Best-tree-so-far хранится; на timeout возвращается. Heap урезается до beam_width при переполнении.
* **Subtree-signature dedup.** `seen_partial` индексируется по кортежу сигнатур стека. Sig инкрементально наследуется через push/apply (терминальные сиги precomputed, EML-узлы — через cache).

## 3. Фазы (revised после encoding-ceiling finding)

| # | Phase | Что | Статус |
|--:|-------|-----|--------|
| 1 | Core infrastructure | AST, RPN, numeric, canonical, compiler | ✅ done — 34 tests |
| 2 | Baseline reproduction | subprocess-обёртка над VA00 Rust binary | ⏳ deferred |
| 3 | Search engine + uniform policy | best-first, beam, dedup, two-stage check | ✅ done — 6 tests |
| 4a | LLM token-level policy на pure EML | Anthropic-SDK + tool-use + batching | ✅ done — 0/9 MEDIUM, throughput-bottlenecked |
| 4b | LLM tree-proposal на pure EML | prompt eval + structural-feedback refinement | ✅ done — 1/2 на K=11 (Sub), 0/2 на K=17 (encoding ceiling) |
| **5** | **Extended-vocabulary search** ⭐ | переход к Profile B/C: vocab `{1, x, y, +, −, ×, /, exp, ln, E, ...}` | 🟨 in progress (этот документ описывает) |
| 5a | Infrastructure: multi-arity ops | `Op(name, args)` AST + arity table + numeric eval | next up |
| 5b | Canonical form via sympy | `tree → sympy → simplify → hash` против commutativity-blowup | next up |
| 5c | Uniform baseline на extended vocab | re-run EASY/MEDIUM, ожидаем большой прирост | next |
| 5d | LLM на HARD tier с extended vocab | sigmoid/tanh/gauss/softplus где uniform exhausted | next (real test of LLM value) |
| 6 | Distilled transformer на pure EML | Hypothesis-driven future work — см. §6 | parked, post-paper |
| 7 | Full benchmark + paper | сравнение треков A vs B, отчёт | post-5d |

**Почему Phase 5, а не Phase 6 (transformer) сразу.** Distillation требует working pure-EML solutions для тренировки — а у нас pure-EML solutions есть только для K≤11. Сначала Phase 5 (extended) расширяет practical results, потом Phase 6 на собранном корпусе deep pure-EML деревьев которые extended search через canonical-form переводит обратно в pure EML.

## 4. Phase 5 — конкретный план

### 4.1. Что меняется в коде

* **`eml/tree.py`.** Добавить `Op(name: str, args: tuple[Node, ...])` ноду. `Eml(left, right)` остаётся как `Op("E", (left, right))` под капотом, или сохраняется как specialized class — решим по эргономике.
* **`eml/ops.py` (новый).** Arity-table + numeric evaluator для каждого op. Минимальный набор: `Plus, Minus, Times, Divide, Exp, Log, Sqrt, Pow, Neg, Inv` (всё arity-1 или arity-2). Реализация через numpy для overflow-safe semantics.
* **`eml/rpn.py`.** Tokenizer для multi-char tokens. Парсер использует arity-table для pop count при каждом op-token-е.
* **`eml/canonical.py`.** Дедуп уже numeric — продолжает работать. **НО** добавить symbolic-canonicalize через sympy перед signature lookup чтобы ловить `x+y == y+x`, `exp(ln(x)) == x`, и т.д. Это снизит cardinality search space на extended vocab.
* **`search/search.py`.** `apply_op(name)` action в дополнение к `apply_eml`. Pop по arity, push по new_node.
* **`policy/uniform.py`** и **`policy/llm.py`.** Vocab passthrough — никаких внутренних предположений про token set.
* **Tests.** Новые tests на `Op` ноду, multi-char RPN, canonical-form dedup, и regression-tests что pure-EML код продолжает работать (Eml как Op("E", _)).

### 4.2. Implementation order (pre-API)

1. AST + arity table (~30 LOC).
2. Multi-char RPN parser (~50 LOC, careful с `Plus`, `Sin` collision).
3. Op evaluator с numpy errstate (~80 LOC).
4. Sympy canonicalize layer (~40 LOC).
5. Search loop adapt (~30 LOC изменений).
6. Tests (~150 LOC, 15-20 новых tests).
7. Re-run benchmark с uniform только. **Без API.**

### 4.3. Validation phase (~$1-2)

Прогнать **uniform** на EASY+MEDIUM с extended vocab. Ожидание:
* EASY: ~9/9 (все базовые формулы становятся K=3-9 в extended).
* MEDIUM: ~5-7/9 (Sin/Cos/Hypot/Avg становятся reachable).
* HARD: 0-2/7 (сигмоид/тангенс/sigmoid требуют ловкой композиции, uniform не справится).

Это **inflate**-ит success rate но **не demonstrates** value LLM. Нужно для проверки что pipeline работает.

### 4.4. Real LLM experiment ($5-10)

**Только HARD tier**. Где uniform exhausted, LLM добивает.

LLM prompt теперь использует extended vocab — Sonnet знает как написать `Sin[x]` или `1/(1+Exp[Minus[x]])` без EML-encoding gymnastics. Encoding gap, который убил Phase 4b, исчезает.

| HARD success rate (LLM) | Decision |
|---|---|
| ≥40% | Pipeline confirmed. Phase 6 (distillation) становится realistic. |
| 20-40% | Партиально работает. Anchor benchmarks для paper. |
| <20% | Даже extended vocab + LLM не вытягивает sigmoid и подобные. Признаём ceiling без углубления. |

### 4.5. Pre-committed decision tree после §4.4

* **Win (≥40%):** идём в Phase 6 — собрать корпус из found extended-vocab solutions, скомпилировать обратно в pure EML через автор'ский compiler, тренировать transformer на pure EML reconstructions. Если transformer достигает success на pure-EML targets (даже на K=11 Subtract-уровне) которые Sonnet не может — это публикуемый результат: "general LLM hits encoding ceiling, distilled transformer breaks through".
* **Partial (20-40%):** writeup как preliminary results. Сохранить data, расписать ограничения честно. Phase 6 ждёт.
* **Fail (<20%):** документировать как negative result. Honest writeup о том что и extended-vocab + Sonnet не вытягивает HARD. Phase 6 не запускается без сильного нового signal.

## 5. Что НЕ меняется

* EML compiler (vendored from VA00) остаётся reference для compilation extended-form → pure EML. Это центральный мост между двумя треками.
* Numeric signature dedup на трансцендентных пробах — продолжает быть основным equivalence detector. Sympy canonicalize только усиливает (особенно для commutative ops).
* Search algorithm shape — best-first, beam, length-norm, anytime. Меняется только vocabulary.

## 6. Track B — distilled transformer на pure EML (parked)

**Hypothesis.** Маленький transformer (3-4 слоя, 64-128 hidden), fine-tuned на корпусе **известных pure-EML деревьев** (полученных из Track A через compiler), может разработать precise mental model EML stack-machine algebra и преодолеть encoding ceiling, на котором Sonnet застрял.

**Что нужно:**
* Корпус: ~10K pure-EML trees от K=3 до K=21+, из (а) Track A solutions компилированных обратно, (б) автор'ского compiler на Feynman dataset, (в) random EML-tree generation с numeric verification.
* Transformer policy с tokenizer на pure-EML grammar (3 терминала + E + special tokens).
* Training: NLL на next-token + entropy regularization на tree-completion task.
* Eval: тот же EASY/MEDIUM/HARD набор что в Track A но pure-EML grammar.

**Why postponed.** Корпус нельзя собрать без Track A. Реалистично 1-2 месяца работы после Phase 5 success.

**Why valuable.** Если работает — это первое демонстрация что **specialized small model превосходит general LLM на narrow formal grammar**. Это публикуемый научный результат сам по себе, отдельно от практических SR-цифр.

## 7. Бенчмарк (revised для extended vocab)

### 8.1. Тестовые наборы

(см. [benchmark/targets.py](benchmark/targets.py) для текущего списка; для extended vocab K-цены пересчитываются)

* **EASY** (9): exp, log, sqr, inv, minus, plus, subtract, times, e — все K=3-7 в extended. Baseline для regression.
* **MEDIUM** (9): log(x/y), hypot, avg, power, log_xy, sin, cos, tan, sqrt — K=5-15 в extended. Должны находиться uniform-ом за секунды; **больше не critical experiment** в pure-EML смысле.
* **HARD** (7): sigmoid, tanh, sinh, cosh, softplus, arcsin, arctan — K=15-25 в extended. **Critical experiment для Track A** — там uniform exhausted, LLM добивает.
* **ML** (3, расширим): log1p, softsign, log-ratio — feature-engineering shapes.

### 8.2. Метрики

1. **Success rate** на каждом tier.
2. **Time-to-solution** — медиана wall-clock для найденных.
3. **Generalization** — MSE на out-of-distribution точках.
4. **Cost** — $ на формулу для LLM policy.
5. **Recoverability into pure EML** — для каждого найденного extended-form solution компилируем обратно в pure EML через автор'ский compiler, фиксируем resulting K. Это feeds Track B corpus.

### 8.3. Протокол

1. Для каждого таргета — 1000 точек в диапазоне (input, target_value).
2. 5 seeds по разным probe-наборам для статистики.
3. Логи: найдено/не найдено, время, found tree (extended + pure-EML compiled), RPN length both, MSE on test/OOD, cost.
4. Сравнение с VA00 baseline (Rust autogen Profile B/C) на equal wall-clock.

## 8. Известные риски (revised)

1. **Sympy canonicalization performance.** Каждое candidate tree → sympy → simplify может стоить миллисекунды. На 100k state expansion — минуты overhead. Mitigation: cache simplified-form по syntactic hash; запускать только при коллизии numeric signature (на финале); использовать `sympy.simplify(form='polynomial')` или fast-path только expand+collect.
2. **Numeric stability в extended vocab.** `+`, `*` могут overflow быстрее чем nested exp. Например `exp(x*y)` на крупных входах. Mitigation: aggressive junk pruning при `apply_op` если subtree-сигнатура хоть на одной пробе non-finite (с conservatively threshold ≥50%, как обсуждали в session 2).
3. **Track A inflate-ит success rate.** Уравнения на extended vocab находятся trivially для значительной части targets. Mitigation: явно отделять metrics на HARD tier (где uniform exhausted) — там реальная демонстрация LLM value. EASY/MEDIUM остаются как regression-tests.
4. **Scope creep в narrative.** Track A смягчает novelty (становится "ещё один SR tool в EML вкусе"). Mitigation: Track B как explicit theoretical contribution, документируется в paper отдельно. Encoding-ceiling finding (см. §0) — самостоятельный научный результат.
5. **VA00 baseline сравнение нечестно по compute.** Mitigation: equal wall-clock, явно отметить language-difference (Rust vs Python).
6. **LLM ($5-15 на HARD tier).** Mitigation: prompt caching, batching ≥16 states, aggressive state-cache.

## 9. Глоссарий

* **EML(x, y) = exp(x) − ln(y)** на принципиальной ветке `ln`. Функционально полон вместе с константой `1`.
* **K** — Колмогоровская сложность ≡ длина RPN-программы ≡ размер дерева в RPN-токенах.
* **RPN** — Reverse Polish Notation, постфиксная запись. Пример: `ln x` = `11xE1EE`, K=7.
* **Signature** — кортеж `qkey()` значений на трансцендентных пробах. Numeric proxy для семантической эквивалентности.
* **qkey(z)** — `(round(re*1e10), round(im*1e10))`. 10-decimal квантизация.
* **Probe** — фиксированная точка (или env переменных) для вычисления signature. Используем (γ, A) и подобные трансцендентные пары.
* **Length-normalized priority** — `−log_prob / K^0.7`. Эвристика из NMT для борьбы с короткостью bias.

## 10. Ссылки

* Paper: [arXiv:2603.21852](https://arxiv.org/abs/2603.21852) — Odrzywolek, "All elementary functions from a single operator", April 2026.
* Reference repo: [VA00/SymbolicRegressionPackage](https://github.com/VA00/SymbolicRegressionPackage). Локально клонирован в `/tmp/sr-eml`.
* `ai-feynman` package — `pip install ai-feynman`. `FeynmanEquations.csv` для Phase 4b corpus.
* Anthropic SDK — `pip install anthropic`. Документация по prompt caching и batching на console.anthropic.com.
* Связанные работы (state-of-the-art neural-guided SR): LLM-SR (ICLR 2025), AlphaEvolve, IdeaSearchFitter, improved MCTS (NeurIPS 2025).
