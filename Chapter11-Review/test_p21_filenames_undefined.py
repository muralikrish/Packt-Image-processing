"""
Chapter 11 – Bug: Undefined variables 'train_images_filenames',
'train_masks_filenames', 'test_images_filenames', 'test_masks_filenames' (Page 21)

The book defines the file lists as:

    train_image_list = sorted(glob('...CameraRGB/*.png'))
    train_mask_list  = sorted(glob('...CameraSeg/*.png'))
    test_image_list  = sorted(glob('...CameraRGB/*.png'))
    test_mask_list   = sorted(glob('...CameraSeg/*.png'))

But then immediately uses completely different variable names:

    train_dataset = tf.data.Dataset.from_tensor_slices(
        (train_images_filenames, train_masks_filenames))   # undefined
    test_dataset  = tf.data.Dataset.from_tensor_slices(
        (test_images_filenames,  test_masks_filenames))    # undefined

Python raises a NameError at runtime.

FIX: Replace the undefined names with the correctly defined list variables:

    train_dataset = tf.data.Dataset.from_tensor_slices(
        (train_image_list, train_mask_list))
    test_dataset  = tf.data.Dataset.from_tensor_slices(
        (test_image_list, test_mask_list))
"""

# Simulate the book code (without TensorFlow)
train_image_list = ["img1.png", "img2.png"]
train_mask_list  = ["mask1.png", "mask2.png"]
test_image_list  = ["test_img1.png"]
test_mask_list   = ["test_mask1.png"]

try:
    # Book uses the wrong variable names:
    _ = (train_images_filenames, train_masks_filenames)
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 21): NameError – {e}")
    print("FIX: Use the correctly defined list variables instead:")
    print("  train_dataset = tf.data.Dataset.from_tensor_slices((train_image_list, train_mask_list))")
    print("  test_dataset  = tf.data.Dataset.from_tensor_slices((test_image_list,  test_mask_list))")
