# Retrieval-Induced Inhibition (RII)

Code for **Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in LLMs**
Arya Fayyazi, Saeid Shokoufa, Seyedarmin Azizi, Erfan Baghaei Potraghloo, Mehdi Kamal, Massoud Pedram (University of Southern California)

A text says "Alice works at Acme" and, much later, "Alice works at Globex". Asked where Alice works, a language model often still says
"Acme". The more often a fact has changed, the worse this gets. Psychologists call it *proactive interference*.

RII reduces it **without training, without labels, and without being told where the old values are**. It changes only the attention of 16 heads.

![Overview](docs/figs/teaser.png)

## How it works
Some attention heads look back at what followed the last time the current words appeared. When "Alice works at" shows up again, they look at
"Acme". RII uses this in three steps:

1. **Record.** The model reads the text. RII stores what these *retrieval heads* look at.
2. **Gate.** It keeps only looks that were caused by an informative repetition, such as a name, and drops those caused by words like "the".
3. **Inhibit.** The model reads the text again. The same heads now attend less to everything that was looked back at.

The latest value is spared by itself: nothing after it looks back at it.

## Results
Accuracy without → with RII. *Interference*: PI-LLM, 46 keys with 24 updates each. *Changed facts*: FC-Fresh, 711 questions. Bold: significant gain.

| Model | Interference | Changed facts |
|---|---|---|
| Qwen2.5-7B | 0.017 → **0.733** | 0.350 → **0.588** |
| Qwen2.5-14B | 0.097 → **0.763** | 0.644 → **0.783** |
| Qwen2.5-72B (4-bit) | 0.457 → **0.664** | 0.774 → **0.842** |
| Qwen3-8B | 0.171 → **0.715** | 0.115 → **0.280** |
| Qwen3-30B-A3B | 0.239 → **0.561** | 0.056 → **0.198** |
| Mistral-7B | 0.012 → **0.085** | 0.208 → **0.692** |
| Llama-3.1-8B | 0.018 → **0.110** | 0.481 → **0.792** |
| Llama-3.3-70B (4-bit) | 0.196 → **0.370** | 0.705 → **0.842** |
| Gemma-3-12B | 0.128 → **0.526** | 0.854 → 0.880 |
| Gemma-3-27B | 0.202 → **0.776** | 0.550 → **0.660** |
| Muse-Glimmer-30B | 0.400 → 0.515 | 0.661 → 0.662 |
| gpt-oss-20b † | 0.098 → 0.072 | 0.350 → **0.444** |
| Qwen3.8-27B † | 0.426 → 0.326 | 0.911 → 0.890 |
| Gemma-4-31B † | 0.530 → 0.593 | 1.000 → 0.994 (small significant loss) |

† Fails the check below, which can be run before use. We do not recommend RII against interference in these models.

## When to use it, and when not
**Good fit:** texts in which a repeated name or key usually announces an update (records, logs, lists of facts), and direct answers without long reasoning.

**Poor fit:**
- **Many similar facts that all stay true.** RII cannot tell an update from an added fact. In long chats it gained 0.039 on changed facts and lost 0.075 on lasting preferences.
- **Models that reason first.** With full reasoning they resolve about 90% of changed facts by themselves.
- **Models that fail the check.** `scripts/mark_stats.py` compares how surprising the same text is in the user's turn and in the model's own turn. If the gap
  is above 0.5 nats per token, RII would also inhibit current values.

## Install
Python 3.10 and one GPU are enough for the 7B and 8B models. The demo also runs on a CPU.

```bash
git clone https://github.com/AryaFayyazi/RII.git && cd RII
pip install -r requirements.txt
```

## Try it
```bash
python examples/demo.py                                     # Qwen2.5-1.5B; one to two minutes on a CPU
python examples/demo.py --model Qwen/Qwen2.5-7B-Instruct    # the main model of the paper; needs a GPU
```
The demo builds three small streams of updates, needs no data, and shows both answers side by side. On a CPU, the 1.5B model gives:
`correct: model alone 1 of 18, with RII 6 of 18`. This model is much smaller than those in the paper, and it still makes many errors.

The core of the demo, to use RII in your own code:
```python
from std import rif as R                       # registers attn_implementation="rif" in transformers
# heads: {layer: [head, ...]}, the 16 heads with the highest R.induction_scores(model, n_layers); found once per model
state = R.GPrefix(model, context_ids, dict(src=heads, dst=heads, beta=80.0, gate="ci30d4+frz+csk4", nin=context_ids.shape[1]))
tokens = state.answer(question_ids, max_new, stop_ids)      # any number of questions from one processed context
```
| Part of the setting | Meaning |
|---|---|
| `beta=80.0` | strength of the inhibition |
| `ci30d4` | a cue must carry at least 3.0 nats; positions up to 4 tokens after its earlier occurrence are inhibited |
| `frz` | the question and the answer add nothing to the trace |
| `csk4` | sink rule for the first four positions. **Leave it out for Llama models.** |

`std/rif.py` stores a full matrix and is meant for up to about 30,000 tokens. For longer texts use `std/rif_fast.py`, which was run on 100,000 tokens on one 48 GB GPU.

## Repeat the main experiment
PI-LLM needs the key and value dictionary of [Wang and Sun (2025)](https://arxiv.org/abs/2506.08184). Download it and set `RII_PI_DICT` to the file.
```bash
python scripts/pi_heads.py --model Qwen/Qwen2.5-7B-Instruct --out results/q7_heads.pt
python scripts/pi_run.py --model Qwen/Qwen2.5-7B-Instruct --heads results/q7_heads.pt --updates 24 \
    --seeds $(seq 400 419) --arms "base,g:ci30d4+frz+csk4:80:src:q" --out results/pi_q7.json      # 0.017 → 0.733
```
In the scripts, `base` is the model alone, `g:ci30d4+frz+csk4:80:src:q` is RII, and `fg:...` is RII with the fast code.

## Repository
| Path | Contents |
|---|---|
| `std/rif.py`, `std/rif_fast.py` | The method (reference and fast version) and all baselines |
| `examples/demo.py` | Small example without data |
| `scripts/*_run.py`, `scripts/rii_harm.py` | One runner per test |
| `scripts/*_build*.py`, `std/fcfresh.py` | Builders of our test data (FC-Fresh, FC-Para, FC-Mix, K-Cal) |
| `scripts/*_analyze.py`, `scripts/make_*.py`, `scripts/fig_*.py` | Analyses, tables and figures |
| `tests/test_rif.py` | Tests of the method; run with `python tests/test_rif.py` |
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | How to rebuild data, tables and figures; every planned test with its result; what did not work |
| [`docs/rii.md`](docs/rii.md) | The project log: every plan, result and deviation, in order |
| `docs/audit/` | The job script behind each reported number |

Paths such as `/path/to/results` in the scripts are placeholders. Third-party data are not included; `docs/EXPERIMENTS.md` says where to get them, and
`DATA_SHA256.txt` lists checksums. We used an LLM-based coding assistant in this project, as the paper states.

## Citation
```bibtex
@misc{fayyazi2026rii,
  title  = {Remembering Can Cause Forgetting, and Should: Retrieval-Induced Inhibition Against Proactive Interference in {LLMs}},
  author = {Fayyazi, Arya and Shokoufa, Saeid and Azizi, Seyedarmin and Baghaei Potraghloo, Erfan and Kamal, Mehdi and Pedram, Massoud},
  year   = {2026},
  url    = {https://github.com/AryaFayyazi/RII}
}
```

## License
MIT, see [LICENSE](LICENSE). It covers our code. Models and third-party data keep their own licenses. The brain surface in the overview figure is derived from the
fsaverage template of FreeSurfer.
