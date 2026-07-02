# Financial Sentiment Fine-Tuning with QLoRA
### Llama 3.2 3B Instruct · FinancialPhraseBank 

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Model](https://img.shields.io/badge/Model-Llama%203.2%203B-purple)
![Method](https://img.shields.io/badge/Method-QLoRA-orange)
![GPU](https://img.shields.io/badge/GPU-Free%20T4-green)

Medium Story about this project: 

https://medium.com/@samiyaalam1710/i-fine-tuned-a-3-2-billion-parameter-ai-model-in-11-minutes-for-free-19a2f2f5bc64

---

## Results

| Model | Accuracy | Δ |
|---|---|---|
| Base Llama 3.2 3B *(no fine-tuning)* | 89.7% | - |
| **Fine-tuned** *(QLoRA, r=16, 3 epochs)* | **97.4%** | **+7.6 pp** |

> Trained **0.75% of model parameters** (24M of 3.2B) · on a free GPU 

---

## What This Project Is

A rigorous end-to-end fine-tuning experiment on financial sentiment classification, designed to demonstrate evaluation methodology as much as model performance.

The model is trained to classify financial news sentences as **positive**, **negative**, or **neutral** from an investor's perspective a task where consistent output format and domain precision both matter.

**What makes this different from a standard fine-tuning tutorial:**

- Evaluation set locked *before* any training decision not after seeing results
- Baseline evaluation with failure categorisation before touching training data
- The exact same eval harness runs on base and fine-tuned model apples-to-apples comparison
- Catastrophic forgetting check on general-purpose prompts

---

## Visualisations

<table>
<tr>
<td><img width="520" height="330" alt="Confusion_matrix" src="https://github.com/user-attachments/assets/aa3e3770-c82e-45b9-83e6-9aa93fd419d3" /></td>
<td>:<img width="500" height="330" alt="Loss_curve" src="https://github.com/user-attachments/assets/bc182995-258b-4dcf-be31-161e91a6cb23" /></td>
</tr>
<tr>

<td align="center"><em>Confusion matrices: base vs fine-tuned</em></td>
<td align="center"><em>Training loss curve
 3 epochs, 297 steps</em></td>
</tr>
</table>

---

## Key Findings

**What fine-tuning improved:**
- Overall accuracy: 89.7% → 97.4% (+7.6 percentage points)
- Format compliance improved significantly, the base model occasionally outputted full sentences instead of single labels; the fine-tuned model is near-perfect on format
- Negative class showed largest F1 gain, the base model had a slight bias toward predicting neutral/positive, which fine-tuning corrected

**What fine-tuning did not fix:**
- 11 examples remain wrong after fine-tuning inspection shows these are genuinely borderline cases where sentiment depends on context not present in the sentence
- 7 regressions introduced, examples the base model got right that the fine-tuned model now gets wrong, suggesting mild overfitting on the label distribution

**Catastrophic forgetting:** None observed. The model correctly answered general-purpose prompts (capitals, arithmetic, translation) after fine-tuning expected with LoRA since the base weights are frozen.

---

## Methodology

```
Phase 1 — Lock eval set (680 examples) → never touched until Phase 5
Phase 2 — Baseline evaluation → 89.7% accuracy, failure categorisation
Phase 3 — Format 1,584 training examples as chat-style instruction pairs
Phase 4 — QLoRA fine-tuning → 12 mins, final loss 0.4077
Phase 5 — Post-eval with same harness → 97.4% accuracy
Phase 6 — Error analysis: what was fixed, what regressed, what persists
```

The eval-first design is intentional. Freezing the test set before making any training decisions is what makes the before/after comparison valid rather than optimistic.

---

## Technical Setup

| Component | Choice | Reason |
|---|---|---|
| Base model | `unsloth/Llama-3.2-3B-Instruct` | Fits on free T4, Apache-2.0, strong baseline |
| Fine-tuning method | QLoRA (4-bit + LoRA) | Trains on 16GB VRAM; 0.75% of params |
| LoRA rank | r=16, α=32 | Standard starting point for task-specific adaptation |
| Target modules | All q/k/v/o + gate/up/down proj | Attention + FFN gives better results than attention-only |
| Optimizer | AdamW 8-bit | Halves optimizer memory vs full AdamW |
| Epochs | 3 | Sufficient for 1,584 examples without overfitting |
| Dataset | `FinancialPhraseBank` `sentences_allagree` | Cleanest subset, all 16 annotators agreed on label |
| Compute | Google Colab free T4 | $0 cost |
| Training time | ~12 minutes | - |

---

## Repo Structure

```
financial-sentiment-finetuning
│
├── Llama 3.2 3B Instruct Fine tuning with QLoRA.ipynb   ← full pipeline, run top to bottom in Colab
│
├── eval/
│   └── eval_set_LOCKED.jsonl              ← 680 test examples, frozen before training
│
├── results/
   ├── baseline_results.jsonl             ← base model predictions (before)
   ├── finetuned_results.jsonl            ← fine-tuned predictions (after)
   ├── confusion_matrix.png               ← side-by-side confusion matrices
   └── loss_curve.png                     ← training loss over 3 epochs

```

---

## How to Run

**1. Open the notebook in Colab:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

> File → Open notebook → GitHub → paste this repo URL

**2. Set up your HuggingFace token:**
- Go to [huggingface.co](https://huggingface.co) → Settings → Access Tokens → New Token (Read)
- In Colab: left sidebar → Secrets → add `HF_TOKEN`

**3. Set runtime to T4 GPU:**
- Runtime → Change runtime type → T4 GPU

**4. Run all cells top to bottom.**

> Expected total time: ~40-50 minutes (includes baseline eval, training, post-eval)

---

## Dataset

**FinancialPhraseBank** (Malo et al., 2014)  and `sentences_allagree` 

| Split | Examples |
|---|---|
| Train | 1,584 |
| Test (locked eval) | 680 |
| **Total** | **2,264** |

Label distribution (train): 58.5% neutral · 28.3% positive · 13.2% negative

---

*Built by Samiya Alam in June 2026*
