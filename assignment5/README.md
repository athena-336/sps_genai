# Assignment 5, Part 1: RL post-training of the Module 8 GPT

`rl_post_train.py` is self-contained. It contains the notebook's GPT, pre-trains it
(or loads `gpt_base.pt`), then post-trains it with RL to answer in a fixed format:

    that is a great question <10 free words> let me know if you have any other questions

(The model is word-level and lower-case with no punctuation, and has no end token, so a
response is a fixed 24 words: 5 prefix + 10 free + 9 suffix.)

## Run
    pip install torch numpy matplotlib
    python rl_post_train.py                 # downloads the novel, ~2000 pre-train steps, then RL
    python rl_post_train.py --warmup_steps 0   # pure RL, no SFT cold start

Outputs: `gpt_base.pt`, `gpt_rl.pt`, `rl_metrics.json`, `rl_curve.png`.

## Method
- Policy: the notebook GPT. Reference model: frozen copy of the policy at the start of RL.
- Reward (0 to 3): fraction of prefix words correct + fraction of suffix words correct + 1 if both exact.
- Algorithm: GRPO-style policy gradient. 8 prompts x 16 samples per step, advantage = reward
  minus the group mean, divided by the group std, loss = -advantage * log pi + 0.02 * KL(pi || ref).
- Optional cold start: 16 supervised steps on the format tokens only (loss is masked on the free middle).
  Without it, pure RL stalled because the model almost never samples "great question" or "let me know".
