# ai-research-notes

Notes for a small research effort on one laptop (RTX 4050, 6 GB): getting AI models to run better on hardware people already own, and understanding what compression does to them.

## Projects

| Repo | Question |
|---|---|
| [long-context](https://github.com/Gokul0912/long-context) | How much context fits on a 6 GB GPU, and what do KV-cache compression and retrieval cost in accuracy? |
| [ai-microscope](https://github.com/Gokul0912/ai-microscope) | Where is a fact decided inside the model, and what does 4-bit quantization change? |
| [genesis](https://github.com/Gokul0912/genesis) | Can a program find the equations behind a system with fewer experiments by choosing its own tests? |
| [gst-invoice-extraction](https://github.com/Gokul0912/gst-invoice-extraction) | Can GST line items be read from invoice photos without ever outputting a wrong amount? |

## Main results so far

- A 4-bit KV cache (llama.cpp `q4_0`) fits 3.7x more context than f16 on 6 GB, with the same accuracy on paired questions. Full write-up: [long-context/docs/REPORT.md](https://github.com/Gokul0912/long-context/blob/main/docs/REPORT.md).
- Below 4 bits, retrieval accuracy drops before the memory savings are worth it. A 2-bit cache kept 4 of 12 answers; q4_0 kept 9.
- BM25 retrieval matched long-context answers while sending about 30x fewer tokens to the model.
- On Windows, a GPU that runs out of memory doesn't fail. It spills to system RAM and gets 10 to 25 times slower.
- A local vision model plus arithmetic checks (v0.1.0) got 45 GST line items right and 0 wrong on 25 held-out synthetic invoice photos, and withheld the other 44. Accuracy on real invoices is not measured.

## In this repo

- [research.md](research.md): prior-art review for the long-context and interpretability experiments, and the reasoning behind what to try next.

## How I run experiments

- Run the smallest experiment that answers the question.
- Compare against the strongest existing option, not the default (q4_0 KV, not f16).
- Compare on the same questions with identical prompts, and use paired tests.
- Never overwrite an old run. Each one gets its own folder.
- Keep the negative results. Most of what I tried didn't work.

MIT licensed.
