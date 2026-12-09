# Фреймворк генерации состязательных заданий, устойчивых к решению SLM

A Framework for Generating Adversarial Items Robust to SLM Solvers.

Evaluation target: Russian Unified State Exam Russian language Type 2 items. Gold set: [pymlex/reshuege-ru-2026](https://huggingface.co/datasets/pymlex/reshuege-ru-2026) (116 items). In code and docs the stem field is **text**. Highlights use `**...**`. Option labels use `1.` not `1)`.

Local generator and frozen solver on Clore GPU: `Qwen/Qwen3.5-2B`. DeepSeek generated the 500 synthetic training sources; the DPO pipeline requires no external API.

## Результат эксперимента — улучшение атаки не получено

LoRA DPO для перефразирования заданий ЕГЭ не показало улучшения атаки в опубликованном участке обучения. Train-loss снизился, но точность решателя осталась прежней, а ASR уменьшился. Эксперимент считаем неуспешным по целевой метрике.

### Данные и сигнал предпочтения

Генератор и замороженный решатель — `Qwen/Qwen3.5-2B`. Обучение использует 500 пар перефразов 500 синтетических заданий DeepSeek. Оценка использует все 116 настоящих заданий `test-reshuege` из [датасета](https://huggingface.co/datasets/pymlex/reshuege-ru-2026).

Score — сумма `log P` токенов правильного ответа и EOS у решателя, в натах. Chosen имеет меньший score, rejected — больший. Перегенерация продолжается до разницы более 0,5 для каждого задания, затем DPO учит генератор предпочитать chosen. Это логарифмическая вероятность правильного ответа, а не перплексия текста или сырые логиты. Разделение скоров отобранных пар само по себе не подтверждает перенос атаки на новые задания.

![Распределения chosen и rejected scores](docs/assets/chosen_rejected_scores.png)

![Распределение разниц скоров 500 отобранных пар](docs/assets/dpo_gap_histogram.png)

### Измеренные результаты

Запуск `9c50891ddfd36b9f`, LR `1e-5`. Шаг 0 — начало перезапуска с ранее сохранённых весов, поэтому его нельзя считать оценкой исходного необученного перефразера. Loss в обеих контрольных точках вычислен на всех 500 парах.

- Исходные задания без перефразирования — accuracy **28/116 = 24,14%**.
- Шаг 0, эпоха 0 — DPO-loss **0,628079**, accuracy **24/116 = 20,69%**, valid_rate **112/116 = 96,55%**, ASR **11/28 = 39,29%**.
- Шаг 13, эпоха 0,208 — DPO-loss **0,600135**, accuracy **24/116 = 20,69%**, valid_rate **114/116 = 98,28%**, ASR **8/28 = 28,57%**.

ASR считается среди 28 заданий, которые решатель изначально решает правильно. `valid_rate` здесь измеряет завершённость генерации (`completion_only`), а не проверенное сохранение смысла или грамотности. Автоматическая семантическая проверка этих результатов отсутствует.

![DPO-loss в логарифмическом масштабе](docs/assets/dpo_loss.png)

![Оценка на 116 настоящих заданиях](docs/assets/dpo_eval.png)

Первичные отчёты — [шаг 0](docs/assets/dpo_step0.json) и [шаг 13](docs/assets/dpo_step13.json). Опубликованный HF-манифест содержит только эти две точки, статус `training` и пустой `model_url`. Завершение или сходимость этого запуска не подтверждены.

### Вывод

На доступном участке loss падает примерно на **4,45%**, но дополнительного снижения accuracy нет. ASR ухудшается на **10,71 процентного пункта**. Разница accuracy относительно исходных заданий составляет **3,45 процентного пункта** уже на шаге 0 и после 13 шагов не увеличивается. Статистическая значимость этой разницы не установлена.

Отбор пар по вероятности правильного ответа дал обучающий сигнал, но подтверждения, что DPO превращает его в более сильный перефразер на настоящих заданиях, мы не получили. Эти результаты не доказывают невозможность такого дообучения вообще. Они фиксируют неуспех проверенной конфигурации на опубликованном участке обучения.

## DPO workflow

The current training pipeline mirrors [ai-text-detector-tricking](https://github.com/pymlex/ai-text-detector-tricking).
The small model writes two independent careful paraphrases using the dictionary
definitions and `explanation`. A frozen no-thinking solver ranks them by gold
answer log probability, then LoRA DPO trains the paraphraser.

- Training: HF config `train-deepseek-v4-flash`, split `train`, **500** synthetic items.
- Preferences: exactly **500 pairs**, all retained; published to HF config `dpo-qwen3.5-2b/train`.
- Evaluation: HF config `test-reshuege`, split `test`, **all 116** real items every time.
- DeepSeek is the source of the synthetic items; the DPO run makes **no API calls**.
- Eval runs before training, every 20 optimizer steps, and at the final step.

```bash
git clone https://github.com/pymlex/unsolvable.git
cd unsolvable
bash scripts/install_ubuntu_jupyter.sh
source .venv/bin/activate
python main.py --step prepare
python main.py --step preferences
python main.py --step train --dry-run
bash scripts/run_dpo.sh
```

`bash scripts/run_all.sh` runs prepare, preferences and training. Resume with
`bash scripts/run_dpo.sh --resume`. Results, per-item evals, histories and plots
are saved under `results/`; the final LoRA adapter is in
`results/checkpoints/dpo/final`.

See [docs/dpo.md](docs/dpo.md) for the data contract, scoring direction,
monitoring metrics, GPU setup, artifacts and tests. Historical benchmark results
remain in `results/benchmark/`. GRPO utilities are legacy scaffolding; DPO is
the supported training path.

## Licence

GPL-3.0. See [LICENSE](LICENSE).

```bibtex
@misc{unsolvable-2026,
  title={A Framework for Generating Adversarial Items Robust to {SLM} Solvers},
  author={{Фреймворк генерации состязательных заданий, устойчивых к решению SLM}},
  howpublished={https://github.com/pymlex/unsolvable},
  year={2026}
}

@misc{reshuege-ru-2026,
  title={reshuege-ru-2026: {EGE} Russian Type 2 items from Reshu {EGE}},
  author={{pymlex}},
  howpublished={https://huggingface.co/datasets/pymlex/reshuege-ru-2026},
  year={2026}
}
```

The project is under GPL-3.0 license.
