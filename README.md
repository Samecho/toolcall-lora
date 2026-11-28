# toolcall-lora

Can a small model tell when to look up inventory, when to read a product spec, and when to leave the tools alone? On 144 requests with new schemas, LoRA eliminated unwanted calls but got five fewer requested calls right than the detailed prompt alone.

| 144 held-out requests | Default prompt | Detailed prompt | Detailed prompt + LoRA |
| --- | ---: | ---: | ---: |
| Valid JSON envelope | 128/144 | 144/144 | 144/144 |
| Correct tool choice, including no call | 82/144 | 96/144 | 133/144 |
| Correct arguments on call requests | 64/96 | 85/96 | 80/96 |
| Correct simulator result on call requests | 64/96 | 85/96 | 80/96 |
| Unwanted calls | 46/48 | 48/48 | 0/48 |

![Tool choice, argument accuracy, simulator results and unwanted calls](results/tool-calls.png)

~~~sh
docker compose run --build --rm experiment
~~~

The same Qwen2.5-1.5B-Instruct weights and greedy decoding settings are used for all three methods. The command runs the evaluator tests, trains a rank-16 LoRA adapter on 256 examples, then writes the per-case scores and adapter to `out/`. The 48 optimizer steps took 23 seconds on an RTX 5070. [Raw counts](results/run.json).

## Data and scoring

Four inventory families are used for training and three for evaluation. The held-out families use different tool names, item and location keys, combinations of item and site, and wording. The prompt always supplies the available schemas. The scorer validates the JSON envelope, checks the requested meaning, and runs the chosen call against a deterministic inventory simulator.

The two prompt variants reached identical JSON validity after the detailed prompt was added. The adapter's gain came from cases where a lookup would have been unnecessary, such as a reminder to check stock tomorrow. It also abstained on some real lookup requests and sometimes confused the item with the location. These are synthetic cases from a single split and seed.

Training uses PyTorch, Transformers, PEFT and TRL's completion-only SFT path. [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) · [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer).
