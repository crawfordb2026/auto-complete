# auto-complete

A small GPT-style language model written from scratch in PyTorch and trained on WikiText-2 to autocomplete sentences.

## Baseline results

The baseline model (4 layers, 4 heads, 256-dim embeddings, 128-token context, 16M parameters) trained for 4,000 steps, about 7 passes over the data, in 25 minutes on an Apple Silicon GPU. Its best checkpoint reaches a perplexity of **248 on validation and 254 on test**. Roughly, that means that on text it hasn't seen, the model is as unsure about each next token as if it were picking evenly from about 250 options. An untrained model starts at about 53,000, which is no better than random guessing over the vocabulary. The model also fits its training text much better than new text (loss 4.40 on training vs 5.51 on validation), so with only 2.3M training tokens, much of what it learns is memorization. Validation loss leveled off near the end but never started rising.

For scale, the table below lists other models. Perplexity is only directly comparable when the tokenizer, text preprocessing, and context length all match. The only like-for-like comparison is the GPT-2 small row, which was scored on this repo's exact test pipeline. GPT-2's training data deliberately excluded Wikipedia, so it had never seen these articles. The other rows come from papers that used their own setups and are there for a rough sense of scale. "Token" and "word" perplexities measure per-token and per-word uncertainty, so they can't be compared with each other. For example, Llama 3 scores worse than Llama 2 even though it is the stronger model, because its larger vocabulary splits text into fewer, harder-to-predict tokens. Frontier models such as GPT-5, Claude, and Gemini don't publish WikiText perplexity.

| Model | Year | Trained on | WikiText-2 test perplexity |
|---|---|---|---|
| **This baseline** (16M) | 2026 | WikiText-2 only (2.3M tokens) | **254** token · 499 word |
| AWD-LSTM | 2017 | WikiText-2 only | 65.8 word (simplified 33k-word vocabulary) |
| GPT-2 small (124M), scored on this pipeline | 2019 | WebText, ~40GB | 39.5 token at 128 context · 24.7 at 1024 |
| GPT-2 XL (1.5B) | 2019 | WebText, ~40GB | 18.3 word |
| Llama 2 7B | 2023 | 2T tokens | 5.47 token (Llama 2 tokenizer, 2048 context) |
| Llama 3 8B / 70B | 2024 | 15T tokens | ~6.1 / ~2.9 token (Llama 3 tokenizer, 2048 context) |

Sources: [GPT-2](https://openai.com/index/better-language-models/), [AWD-LSTM](https://arxiv.org/abs/1708.02182), [Llama 2 7B](https://arxiv.org/abs/2402.15319), [Llama 3 8B](https://arxiv.org/abs/2602.17681), [Llama 3 70B](https://arxiv.org/abs/2501.16385). Word-level figures for this baseline divide the same total loss by the number of words in the original WikiText split.

## Progress log

### 2026-11-29: more data vs. a better model

Each run below got the same compute as the baseline: 16.4M training tokens processed, which takes about 25–45 minutes on an M4 MacBook Air. Every run was scored on the same WikiText-2 test set, and the extra data was checked so none of the test text leaked in. On data: adding 4M tokens of other Wikipedia articles (WikiText-103) cut test perplexity from 254 to 207. Adding web text after that made results worse: 237 with FineWeb-Edu and 261 with general FineWeb. With compute fixed, web pages take training time away from the Wikipedia-style text the test measures. Data that matches the test domain was what helped. Unrelated data hurt. On the model: more dropout hurt (270 at 0.2, 302 at 0.3), which showed the model was under-trained at this budget rather than over-fit. A 512-token context also hurt (288). Shifting block boundaries at random each pass and raising the learning rate each helped a little. The big win was a larger model (6 layers, 384-dim, 30M parameters), which scored 224. Rerunning the same config with a different seed changes the result by only about ±0.3, so these differences are real.

Putting both together gives the 2×2 below. Better data alone gave −18%, the better model alone gave −12%, and both together gave −31% (175.5). That's slightly more than the two effects added up, because the bigger model benefits more from extra data. Validation loss was still falling at the last step of the best run, so more compute is probably the next thing to try. Full results are in [docs/results.md](docs/results.md).

| test perplexity | baseline model (4 layers, 256-dim) | tuned model (6 layers, 384-dim, random offsets) |
|---|---|---|
| **WikiText-2 only** (2.3M tokens) | 254.3 | 223.9 |
| **+ WikiText-103** (6.3M tokens) | 207.3 | **175.5** |

![Test perplexity as training data is added](docs/data_scaling.png)
