"""
Chapter 11 – Bug: 'test_loader' is never defined (Page 26)

The PyTorch training snippet creates only 'train_loader':

    train_loader = DataLoader(LyftDataset(train_images, train_masks), ...)

But the evaluation loop immediately below uses 'test_loader':

    for images, masks in tqdm(test_loader, desc="Evaluating"):   # undefined

'test_loader', 'test_images', and 'test_masks' are never defined or assigned.

FIX: Add before the evaluation loop:

    test_images = sorted(glob.glob(
        "lyft-udacity-challenge/dataA/dataA/CameraRGB/*.png"))
    test_masks  = sorted(glob.glob(
        "lyft-udacity-challenge/dataA/dataA/CameraSeg/*.png"))
    test_loader = DataLoader(
        LyftDataset(test_images, test_masks),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=True)
"""

# Simulate the book code (minimal reproduction without torch/DataLoader)
train_images = ["img1.png", "img2.png"]
train_masks  = ["mask1.png", "mask2.png"]

# Book creates only train_loader; test_loader is never defined
train_loader = [(train_images, train_masks)]   # stand-in

try:
    for images, masks in test_loader:           # NameError: 'test_loader' not defined
        pass
    print("UNEXPECTED: No error raised")
except NameError as e:
    print(f"BUG CONFIRMED (Page 26): NameError – {e}")
    print("FIX: Define test_images, test_masks, and test_loader before the evaluation loop.")
These are the comments added in the document. 1,2,3, 5, 6, 8, 9, 10, 12, 13, 14. 
Can you provide answers to the Reviewer_questionnaire so that I copy paste the answers to fill the form and submit.