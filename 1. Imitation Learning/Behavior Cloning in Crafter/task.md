# Behavior Cloning in Crafter

Teach a neural network to play a small version of Crafter by copying an expert. Reuse the ResNet body, action sampling, and training loop from Go; build a head that turns the 9x9 view into one of seven actions.

The notebook starts in the small run (`IS_UNITTEST = True`), the one grading uses. Set `IS_UNITTEST = False` for a full run with `FULL_RUN` of the controls: 100 expert games, 30 epochs and 100 test worlds, enough to watch the intended behavior—collecting wood, placing a table, making a pickaxe, and mining stone. To debug a complete run first, set `DEMONSTRATION_GAMES = 16` and `EPOCHS = 5` there. Compare the agent's return (the log-return of the notebook) across those test worlds as well.
