# Model checkpoints

fold1 through fold4 store the HOG classifier, landmark weights, image classifier and final MobileNetV2 blocks, validation weight and frame probabilities. The shared ImageNet weights are checksum-verified in network.py. The demo uses fold1. Files under initial_fold* are from the first diagnostic run before correcting phone orientation. The active workflow ignores them.
