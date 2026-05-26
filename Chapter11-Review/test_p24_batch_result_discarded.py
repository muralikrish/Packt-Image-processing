"""
Chapter 11 – Bug: 'processed_test_image_ds.batch(1)' — result discarded (Page 24)

The model evaluation block reads:

    processed_test_image_ds.batch(1)                                # result discarded
    test_dataset = processed_test_image_ds.cache().shuffle(BUFFER_SIZE).batch(1)
    evaluate_model(unet1, test_dataset)

In TensorFlow, tf.data Dataset methods are immutable — they return a NEW dataset
object; they do not modify in place. The first line calls .batch(1) on
processed_test_image_ds but throws away the returned dataset. This is dead code —
the line has no effect whatsoever on the program state.

Secondly, the test dataset is built with .shuffle() which introduces random ordering.
Evaluation datasets are typically NOT shuffled, as shuffling during evaluation provides
no benefit and makes results non-reproducible.

FIX: Remove the dead first line and drop .shuffle() from evaluation:

    test_dataset = processed_test_image_ds.cache().batch(BATCH_SIZE).prefetch(AUTOTUNE)
    evaluate_model(unet, test_dataset)
"""

# Demonstrate that Dataset-like methods return new objects (do not modify in place)
class FakeDataset:
    def __init__(self, name):
        self._name = name
    def batch(self, n):
        return FakeDataset(f"{self._name}.batch({n})")
    def cache(self):
        return FakeDataset(f"{self._name}.cache()")
    def shuffle(self, n):
        return FakeDataset(f"{self._name}.shuffle({n})")
    def __repr__(self):
        return f"Dataset({self._name})"

processed_test_image_ds = FakeDataset("processed_test")

# Book code: line 1 — result discarded
result = processed_test_image_ds.batch(1)  # this NEW dataset is thrown away
print(f"processed_test_image_ds after .batch(1) call: {processed_test_image_ds}")
print(f"  (unchanged — the batched dataset was: {result})")

# Book code: line 2 — overrides with a different pipeline
test_dataset = processed_test_image_ds.cache().shuffle(1000).batch(1)
print(f"test_dataset: {test_dataset}")

print()
print("BUG CONFIRMED (Page 24): First line 'processed_test_image_ds.batch(1)' is dead code.")
print("  The result is immediately discarded; the original dataset is unchanged.")
print("  Additionally, .shuffle() on an evaluation dataset is unnecessary and harms reproducibility.")
print("FIX: Remove the first line; drop .shuffle() from the test dataset pipeline.")
