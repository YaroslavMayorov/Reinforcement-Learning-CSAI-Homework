# Policy Gradient in Go

Train a Go policy only against the opponents listed in the training call:
the random Go bot and, in the full run, Pachi 500. Choose between the listed
opponents with equal probability for each game.
Record the learner's moves, discounted rewards, and action
probabilities; train for 10 epochs on every rollout batch with the clipped
proximal loss. Clipped share is reported after training, without early stopping.

Complete the shared training loop in `source/code/rl/train_loop.py` and the
policy gradient cycle in `source/code/rl/policy_gradient.py`. The full run
samples four games concurrently. Its multiline progress display reports
rollout win rates separately for each sampled opponent. After each rollout
batch, the live plot shows mean rewards from those same games, grouped by
opponent. The final cells show separate benchmark and recorded games.
