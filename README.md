# Transformer Architecture by Hand

Build the full encoder-decoder transformer from scratch in NumPy, one box of the diagram at a time.
A sequel to [Deep Learning from Scratch](https://github.com/imtiazNDMA/deep-learning-from-scratch).

One question drives the whole course:

> **How can a machine read `December 17, 2026` and write `2026-12-17`, *without being told the rule*?**

![Where the trained model looks while it writes each character](docs/images/attention.png)

*Rows: the character being written. Columns: what the model reads. Nobody programmed this: it appears during about a minute of training on an ordinary CPU.*

- **Nothing is hidden.** Every box is calculated by hand, written in NumPy, drawn, and checked, including every backward pass.
- **It really works.** 33,483 parameters, 7,000 training dates, and 99.8 to 100 % of unseen dates completely right (3 random starts).
- **It is honest.** Claims are tested, and notebooks say so when a famous improvement did not help our small model.
- **You finish by building it yourself:** a capstone in seven stages, each with automatic checks.

**You need** basic Python and NumPy, matrix products, and the idea of gradient descent (the first course covers all of it).

## Quick start

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/imtiazNDMA/transformer-architecture-by-hand.git
cd transformer-architecture-by-hand
uv sync
uv run jupyter lab
```

Solve the exercises in [`student/`](student), and compare with [`course/`](course), which contains the solutions and the instructor notes. No internet or graphics processor is needed after the installation.

## Course map

| | Notebook | You learn to |
|:-:|---|---|
| 00 | [`00_live_lecture`](course/0_live_lecture/00_live_lecture.ipynb) | the whole story in a 2-hour class, with live training |
| 01 | [`01_the_big_picture`](course/1_text_to_vectors/01_the_big_picture.ipynb) | name every box of the diagram, and score the task honestly |
| 02 | [`02_tokens_and_embeddings`](course/1_text_to_vectors/02_tokens_and_embeddings.ipynb) | turn text into ids, batches and vectors |
| 03 | [`03_positional_encoding`](course/1_text_to_vectors/03_positional_encoding.ipynb) | tell the model where each token stands |
| 04 | [`04_attention_intuition`](course/2_attention/04_attention_intuition.ipynb) | see attention as a soft lookup |
| 05 | [`05_scaled_dot_product_attention`](course/2_attention/05_scaled_dot_product_attention.ipynb) | calculate attention by hand and write it in NumPy |
| 06 | [`06_masking`](course/2_attention/06_masking.ipynb) | hide padding and the future, and prove that it works |
| 07 | [`07_multi_head_attention`](course/2_attention/07_multi_head_attention.ipynb) | split, attend and join several heads at once |
| 08 | [`08_cross_attention`](course/2_attention/08_cross_attention.ipynb) | let the decoder read the encoder |
| 09 | [`09_add_norm_and_feed_forward`](course/3_full_architecture/09_add_norm_and_feed_forward.ipynb) | keep deep stacks alive, and let each token think |
| 10 | [`10_encoder_and_decoder_layers`](course/3_full_architecture/10_encoder_and_decoder_layers.ipynb) | wire the boxes into layers, and find silent wiring mistakes |
| 11 | [`11_the_full_forward_pass`](course/3_full_architecture/11_the_full_forward_pass.ipynb) | run the whole diagram, from text to probabilities |
| 12 | [`12_backprop_through_attention`](course/4_training/12_backprop_through_attention.ipynb) | send the error back through attention, by hand |
| 13 | [`13_backprop_through_the_model`](course/4_training/13_backprop_through_the_model.ipynb) | do the same for every box, and check every gradient |
| 14 | [`14_training`](course/4_training/14_training.ipynb) | train it, and watch attention appear |
| 15 | [`15_decoding_and_looking_inside`](course/4_training/15_decoding_and_looking_inside.ipynb) | see how it writes, where it looks and what it really needs |
| 16 | [`16_gpt_and_bert`](course/5_beyond_the_original/16_gpt_and_bert.ipynb) | keep one half of the diagram: a GPT that invents dates, a BERT that fills gaps |
| 17 | [`17_modern_transformers`](course/5_beyond_the_original/17_modern_transformers.ipynb) | swap in pre-norm, RMSNorm, SwiGLU and RoPE, and write a KV cache |
| 18 | [`18_pytorch_implementation`](course/5_beyond_the_original/18_pytorch_implementation.ipynb) | show that PyTorch computes exactly what you wrote |
| 19 | [`19_student_exercises`](course/6_assessment/19_student_exercises.ipynb) | prove it: questions, calculations, bugs, and the capstone |

From notebook 14 on, the notebooks import [`transformer.py`](transformer.py): the same code in one file. Notebook 13 checks that both agree.

## For maintainers

The plan behind the course is in the [design document](docs/superpowers/specs/2026-12-17-transformer-course-design.md). Edit only `course/`. After changing a notebook:

```bash
uv run python scripts/clean_notebooks.py   # drop widget state
uv run python scripts/make_student.py      # regenerate student/
uv run python scripts/make_figures.py      # redraw docs/images/
```
