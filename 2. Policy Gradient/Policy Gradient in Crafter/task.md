# Policy Gradient in Crafter

Train a Crafter policy from its own episodes using the same `process_rollouts`,
`proximal_loss`, and `train_proximal_policy_gradient` functions as the Go task.
The PPO trainer reuses the shared MiDL training loop. Follow episode return and
goals on fixed test worlds, then watch the trained policy play. Episodes end
when the agent dies or after 10,000 agent actions; the video stops on the
last displayed agent's final frame.

Set `IS_UNITTEST = False` for the full run.
