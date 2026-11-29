# Excerpt from Meta SAM3 model_builder.py, pinned commit f92a5efc4001ebfe9d050d43e61f6fb10e02d73c.
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.
# Exact seven-line function excerpt for CPU regression only; not used for real inference.
# Full source SHA256: 60cef72b1f7e4a2162d1c3f1ad2c0451bbbdc10e3484433a9aa2d016fed6b448

def _setup_device_and_mode(model, device, eval_mode):
    """Setup model device and evaluation mode."""
    if device == "cuda":
        model = model.cuda()
    if eval_mode:
        model.eval()
    return model
