# Behavior Cloning in Go

Teach a neural network to play Go on a 9x9 board by copying an expert, the Go engine Pachi with 1000 random games per move (about 8 kyu) playing against itself: build the residual policy network, write the action sampling and the training loop, then let the agent play the built-in bot and measure its rank against the Go engine Pachi.