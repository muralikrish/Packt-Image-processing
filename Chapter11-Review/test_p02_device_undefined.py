"""
Chapter 11 – Bug: 'device' variable is used but never defined (Page 2)

The SAM code calls sam.to(device) and later uses 'device' in other model
calls, but 'device' was never assigned. Python will raise a NameError.

FIX: Add the following line BEFORE the line that loads/moves the model:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
"""

# Reproduce the NameError without requiring torch/CUDA
try:
    # Simulate: sam.to(device) where 'device' was never assigned
    class FakeModel:
        def to(self, d): return self

    sam = FakeModel()
    sam.to(device)   # NameError: name 'device' is not defined
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 2): NameError – {e}")
    print("FIX: Add before model loading:")
    print("  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')")
