"""
Chapter 12, Pages 32-33 – Section 8 Federated Training Loop
Bug: Two problems in the federated training loop shown in the book:
 (1) The result of local_train() is assigned to `w` but never appended to local_weights.
 (2) global_model.load_state_dict(fedavg(local_weights)) is called inside the inner
     client loop (before all clients have trained), causing fedavg([]) with an empty
     list — IndexError on first call.

PART 1 – Reproduce both bugs
PART 2 – Show corrected loop structure
"""

import copy

# Simulate model weights as plain dicts (no PyTorch required)
def local_train_stub(model_weights):
    """Simulate local training – returns updated weights."""
    return copy.deepcopy(model_weights)

def fedavg_correct(weights):
    avg = copy.deepcopy(weights[0])
    for key in avg.keys():
        for i in range(1, len(weights)):
            avg[key] = avg[key] + weights[i][key]
        avg[key] = avg[key] / len(weights)
    return avg

initial_weights = {'layer1': 1.0, 'layer2': 2.0}
clients = [0, 1, 2]   # 3 dummy clients
rounds  = 2

# ---- PART 1: Buggy loop (as in book) ----------------------------------------
print("=== PART 1: Buggy training loop ===")
print("Book code (pseudo):")
print("  for r in range(rounds):")
print("      local_weights = []")
print("      for client_loader in clients:")
print("          w = local_train(local_model, client_loader)  # w never appended!")
print("          global_model.load_state_dict(fedavg(local_weights))  # empty list on 1st call")
print()

global_weights = copy.deepcopy(initial_weights)
for r in range(1):   # one round to capture the bug
    local_weights = []
    for client in clients:
        w = local_train_stub(global_weights)
        # BUG 1: w is never appended → local_weights stays empty
        # BUG 2: fedavg called with empty list → IndexError
        try:
            global_weights = fedavg_correct(local_weights)
            print("No error (unexpected)")
        except IndexError as e:
            print(f"CONFIRMED IndexError on client {client} (empty local_weights): {e}")
            break

# ---- PART 2: Corrected loop -------------------------------------------------
print("\n=== PART 2: Corrected training loop ===")

global_weights2 = copy.deepcopy(initial_weights)
for r in range(rounds):
    local_weights = []
    for client in clients:
        w = local_train_stub(global_weights2)
        local_weights.append(w)            # FIX 1: collect each client's weights
    # FIX 2: aggregate AFTER all clients have trained
    global_weights2 = fedavg_correct(local_weights)
    print(f"Round {r}: aggregated {len(local_weights)} client weights → OK")

print("\nFix summary:")
print("  MISSING:    local_weights.append(w)          ← must collect each client's weights")
print("  MISPLACED:  global_model.load_state_dict(...) ← must be OUTSIDE the client loop")
