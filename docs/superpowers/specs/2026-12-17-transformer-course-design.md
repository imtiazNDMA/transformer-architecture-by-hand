# Transformer Architecture by Hand: course design

**Status: approved.** Items marked *(call)* are proposals, not things the course owner asked for.

## 1. Intent

A hands-on sequel to *Deep Learning from Scratch*. **At the end, students can build the full encoder-decoder transformer diagram from scratch in NumPy**: every box, forward and backward, trained and producing correct output.

**Asked for by the owner**
- Jupyter notebooks, as visual and interactive as possible.
- Basic packages: NumPy, Matplotlib and similar.
- Cover everything, with the attention mechanism in detail.
- A separate folder and repo.
- The original transformer first, then GPT.

**Audience** *(call)*: people who finished the first course or know the same material (matrix multiplication, softmax, cross-entropy, gradient descent, chain rule). Notebook 01 has a self-check and a short refresher.

**Non-goals**
- Fluent text generation, large datasets or GPU training.
- Subword tokenizer training. Characters are the tokens; BPE gets a short explanation.
- Re-teaching the first course.

**It has failed if** a student can run every notebook but cannot write multi-head attention in an empty file.

## 2. Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. Original encoder-decoder, then GPT** | Covers self-, masked and cross-attention; longest | **Chosen by the owner** |
| B. GPT only | Shorter, closest to current LLMs; no encoder or cross-attention | No |
| C. One component at a time | Easiest to write; never becomes one trained model | No |

## 3. The running example

**Task:** rewrite a date in standard form, one character at a time.

| Input | Output |
|---|---|
| `17 Dec 2026` | `2026-12-17` |
| `December 17, 2026` | `2026-12-17` |
| `17 December 2026` | `2026-12-17` |
| `17/12/2026` | `2026-12-17` |

Dates are generated in NumPy (1950 to about 2049). There are 43 tokens: 40 characters plus PAD, BOS and EOS. Every answer is right or wrong, so the score is **exact match on dates that never appear in training**.

**Hand-calculation example** *(call)*: three word tokens, one head, `d_k = 4` so the scaling factor is exactly 2, small whole-number Q, K and V. The same numbers are used in notebooks 04-08 and in the attention part of 12. Exact values are chosen during the build and asserted in code.

**Intuition example** *(call)*: "the cat sat because it was tired", with hand-set vectors. It is labelled as hand-set, not learned.

## 4. Model and measured results

The model follows the diagram: **post-norm** (Add & Norm after each sublayer), sinusoidal positions, ReLU feed-forward, separate input and output embeddings.

**Default** *(call)*: `d_model = 32`, 4 heads, 1 encoder layer, 1 decoder layer, feed-forward 128. That is 33,867 parameters in the test version below. The notebooks leave out the biases in attention: 33,483 parameters, also 100 % (2 seeds). The code accepts any number of layers.

A throwaway NumPy version was run on the owner's computer, CPU only, batch 64, Adam with warm-up and decay, 7,000 training pairs, 500 test pairs with unseen dates:

| Model | Parameters | Exact match at step 500 | Exact match at step 1,500 | Time to step 1,500 |
|---|---|---|---|---|
| **d32, 1 layer** (3 seeds) | 33,867 | 89-97 % | 100 % on all three | 32-33 s |
| d64, 1 layer | 125,035 | 97 % | 100 % | 64 s |
| d32, 2 layers | 63,563 | 93 % | 100 % | 60 s |
| d64, 2 layers | 241,771 | 99 % | not reached (run capped) | - |

- Handwritten gradients matched numerical gradients to within 1.1e-10 (sampled entries of every parameter array, 2-layer model).
- Cross-attention is readable: day digits point at the day, year digits at the year. One head is sharp; four heads averaged are blurry, so **heads are plotted separately**.
- Attention is not always where a person would look. For `December 17, 2026`, the one-head model looks at the `b` when writing the first day digit and is still right. Notebook 15 teaches this directly.

**Not measured yet:** the GPT and BERT versions in notebook 16, and how the modern variants in 17 compare.

## 5. Notebooks

Twenty in total, slightly more than the 16-18 plus a lecture first suggested, because backpropagation gets two.

Every notebook opens with the architecture diagram, **with the boxes built so far coloured in and the rest grey**. It is the progress bar of the course.

| # | Notebook | Students build | Main visual or slider |
|---|---|---|---|
| **0** | **Live lecture** | | |
| 00 | live_lecture | The whole story in 2 hours | Best demo from each part |
| **1** | **Text to vectors** | | |
| 01 | the_big_picture | Date generator; self-check and refresher | Clickable tour of the diagram |
| 02 | tokens_and_embeddings | Tokenizer, padding, embedding lookup | Text → ids → rows of a matrix |
| 03 | positional_encoding | Sinusoidal encoding | Wave and heatmap; position and dimension sliders |
| **2** | **Attention** | | |
| 04 | attention_intuition | Dot-product similarity, soft lookup | Drag a query vector, watch the weights move |
| 05 | scaled_dot_product_attention | Q, K, V and the full formula, by hand then in code | Cell-by-cell animation; softmax with and without scaling |
| 06 | masking | Padding and causal masks | Toggle masks on the heatmap |
| 07 | multi_head_attention | Split, attend, join, project | One heatmap per head; reshape drawn as blocks |
| 08 | cross_attention | Decoder queries, encoder keys and values | Lines between two strings |
| **3** | **The full architecture** | | |
| 09 | add_norm_and_feed_forward | Residuals, layer norm, feed-forward | Signal size through depth, with and without each part |
| 10 | encoder_and_decoder_layers | Both green boxes, stackable | Shapes flowing through each box |
| 11 | the_full_forward_pass | Linear, softmax, loss, parameter count | One date traced through the whole diagram |
| **4** | **Training** | | |
| 12 | backprop_through_attention | Gradients of softmax, Q, K, V, by hand and checked | Backward pass, step by step |
| 13 | backprop_through_the_model | Layer norm, residuals, embeddings, whole model | Gradients flowing down the diagram |
| 14 | training | Teacher forcing, Adam, warm-up, training loop | Attention forming during training |
| 15 | decoding_and_looking_inside | Greedy and beam search; removing parts to see what breaks | Step-by-step generation; type your own date |
| **5** | **Beyond the original** | | |
| 16 | gpt_and_bert | Remove the decoder or the encoder and retrain | Three architectures side by side |
| 17 | modern_transformers | Pre-norm, RMSNorm, SwiGLU, RoPE, KV cache | RoPE rotation; cached versus uncached work |
| 18 | pytorch_implementation | The same model in PyTorch, weights copied across | Output differences |
| **6** | **Assessment** | | |
| 19 | student_exercises | Questions, calculations, debugging and the capstone | - |

**Capstone:** starting from an empty notebook, build the diagram. Staged checks cover attention, masks, multi-head, each layer, full forward pass, gradients and training. Pass: gradients match numerical ones **and** at least 95 % exact match on unseen dates. *(call)*

## 6. Teaching format

Carried over from the first course:
- Objectives, problem, hand calculation, NumPy, visual, experiment, misconceptions, exercises, knowledge check, takeaways.
- Predict → Run → Explain for experiments.
- Hand calculations asserted in code; exercises have check cells.
- Every slider has a static plot beside it.
- Solutions between `### SOLUTION` markers; teaching notes in cells tagged `instructor`.
- `course/` is edited; `student/` is generated.

**Visual rules:** diagram colours stay fixed throughout (attention pink, Add & Norm yellow, feed-forward orange, linear blue, softmax purple). Attention weights use one blue scale from 0 to 1. Signed values use blue-white-red centred at zero. Gradients are dashed red. Every array plot shows its shape.

**The diagram is redrawn in Matplotlib** *(call)*. The supplied image looks like it comes from another site, so it is a reference only and is not put in the public repo.

## 7. Technical decisions *(calls)*

- **Tools:** uv, Python 3.12 and the first course's pinned versions. PyTorch (CPU) is used only in notebook 18.
- **Code sharing:** notebooks 01-13 write out the code they need. From 14 on, notebooks import `transformer.py`, which holds the same code assembled, about 150-200 lines. Notebook 13 asserts that its own code and the module give identical outputs and gradients, so they cannot drift.
- **Style:** small classes with `forward` and `backward`, readable names, shapes in comments.
- **Run time:** no notebook trains longer than about 90 seconds at a time. Offline after installation.
- **Scripts:** `make_student.py` and `clean_notebooks.py` are copied from the first course.

```text
transformer-architecture-by-hand/
├── course/            0_live_lecture ... 6_assessment
├── student/           generated
├── transformer.py     the assembled model
├── scripts/
├── docs/
├── pyproject.toml, uv.lock, README.md, LICENSE
```

## 8. Done means

- Every notebook runs top to bottom from a clean kernel without errors.
- All hand calculations and exercise solutions pass their checks.
- Every figure has been looked at.
- The trained model reaches 100 % on the fixed seed, and PyTorch outputs match NumPy.
- `student/` contains no solutions.

**Build order:** module and notebook 05 first, as the sample for style and depth. The owner reviews it, then the rest follow part by part. The live lecture is built last, from the best demos.

## 9. Left to the builder

Exact hand-example numbers, exercise wording, slider ranges, figure layouts, and time estimates per notebook.
