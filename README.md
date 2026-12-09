# A Framework for Generating Adversarial Items Robust to SLM Solvers

A Framework for Generating Adversarial Items Robust to SLM Solvers.

Evaluation target: Russian Unified State Exam Russian language Type 2 items. Gold set: [pymlex/reshuege-ru-2026](https://huggingface.co/datasets/pymlex/reshuege-ru-2026) (116 items). In code and docs the stem field is **text**. Highlights use `**...**`. Option labels use `1.` not `1)`.

Local generator and frozen solver on Clore GPU: `Qwen/Qwen3.5-2B`. DeepSeek generated the 500 synthetic training sources; the DPO pipeline requires no external API.

## Experimental result — no improvement in attack effectiveness

LoRA DPO for EGE item paraphrasing did not improve attack effectiveness over the published training interval. Training loss decreased, solver accuracy remained unchanged, and ASR decreased. We consider the experiment unsuccessful on the target metric.

### Data and preference signal

The generator and frozen solver both use `Qwen/Qwen3.5-2B`. Training uses 500 paraphrase pairs from 500 synthetic DeepSeek items. Evaluation uses all 116 real items in `test-reshuege` from the [dataset](https://huggingface.co/datasets/pymlex/reshuege-ru-2026).

The score is the sum of the solver's `log P` values for the correct answer tokens and EOS, measured in nats. Chosen has the lower score and rejected the higher score. Candidates are regenerated until the gap exceeds 0.5 for every item, then DPO trains the generator to prefer chosen. This score measures the log probability of the correct answer. Separation between the selected pair scores alone does not establish attack transfer to new items.

![Chosen and rejected score distributions](docs/assets/chosen_rejected_scores.png)

![Score gap distribution for the 500 selected pairs](docs/assets/dpo_gap_histogram.png)

### Measured results

Run `9c50891ddfd36b9f` uses LR `1e-5`. Step 0 starts a restart from previously saved weights and therefore does not measure an untrained paraphraser. Loss at both checkpoints is evaluated on all 500 training pairs.

- Original items without paraphrasing — accuracy **28/116 = 24.14%**.
- Step 0, epoch 0 — DPO loss **0.628079**, accuracy **24/116 = 20.69%**, valid_rate **112/116 = 96.55%**, ASR **11/28 = 39.29%**.
- Step 13, epoch 0.208 — DPO loss **0.600135**, accuracy **24/116 = 20.69%**, valid_rate **114/116 = 98.28%**, ASR **8/28 = 28.57%**.

ASR is measured over the 28 items the solver originally answers correctly. Here, `valid_rate` measures generation completion (`completion_only`). Semantic preservation and grammatical correctness are not automatically verified in these results.

![DPO loss on a logarithmic scale](docs/assets/dpo_loss.png)

![Evaluation on all 116 real items](docs/assets/dpo_eval.png)

Source reports are available for [step 0](docs/assets/dpo_step0.json) and [step 13](docs/assets/dpo_step13.json). The published HF manifest contains only these two checkpoints, status `training`, and a null `model_url`. Completion and convergence of this run are unconfirmed.

### Conclusion

Over the available interval, loss decreases by approximately **4.45%**, with no further reduction in solver accuracy. ASR worsens by **10.71 percentage points**. The accuracy difference from the original items is already **3.45 percentage points** at step 0 and does not increase after 13 steps. Statistical significance of this difference has not been established.

Selecting pairs by correct-answer probability provided a training signal, but we found no evidence that DPO converted it into a stronger paraphraser on real items. The observed failure applies to the tested configuration over the published training interval. It does not establish that this type of fine-tuning is generally impossible.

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
  author={{pymlex}},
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
