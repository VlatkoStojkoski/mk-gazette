"""Training code for the two models this project made: the line reader (a CTC recogniser) and the page reader (a LoRA
fine-tune of Qwen3.5-2B-Base). `line_data` and `page_data` make the training sets; `line_reader` and `page_reader` train.
docs/training.md says, for each model, what it was trained on, with which settings, on what machine, and what of it cannot
be reproduced bit for bit."""
