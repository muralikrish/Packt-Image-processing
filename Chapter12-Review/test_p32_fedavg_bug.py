"""
Chapter 12, Page 32 – Section 8 Federated Learning
Bug: The fedavg() function shown in the book only divides the first client's weights
     by len(weights) but never sums in the other clients' parameters.
     The correct FedAvg must first accumulate all clients' weights, then divide.

PART 1 – Reproduce: book's fedavg ignores clients 2..K
PART 2 – Correct fedavg that sums then divides
"""

import copy

# Simulate 3 clients' model weights as plain dicts (no PyTorch needed)
client_weights = [
    {'layer1': 1.0, 'layer2': 1.0},   # client 0 – all weights = 1
    {'layer1': 2.0, 'layer2': 2.0},   # client 1 – all weights = 2
    {'layer1': 3.0, 'layer2': 3.0},   # client 2 – all weights = 3
]
# Expected FedAvg: (1+2+3)/3 = 2.0 for every parameter

# ---- PART 1: Buggy fedavg from the book ------------------------------------
print("=== PART 1: Buggy fedavg (book version) ===")

def fedavg_buggy(weights):
    avg = copy.deepcopy(weights[0])
    for key in avg.keys():
        avg[key] /= len(weights)   # BUG: only divides client-0, never sums others
    return avg

result_buggy = fedavg_buggy(client_weights)
print(f"  Expected average: 2.0")
print(f"  Buggy fedavg:     {result_buggy['layer1']:.4f}   "
      f"← WRONG (only client-0 weight / 3 = {1.0/3:.4f})")

# ---- PART 2: Correct fedavg ------------------------------------------------
print("\n=== PART 2: Correct fedavg ===")

def fedavg_correct(weights):
    avg = copy.deepcopy(weights[0])
    for key in avg.keys():
        for i in range(1, len(weights)):          # FIX: accumulate all clients
            avg[key] = avg[key] + weights[i][key]
        avg[key] = avg[key] / len(weights)        # then divide
    return avg

result_correct = fedavg_correct(client_weights)
print(f"  Expected average: 2.0")
print(f"  Correct fedavg:   {result_correct['layer1']:.4f}   ← CORRECT")

print("\nFix summary:")
print("  WRONG (book):")
print("      for key in avg.keys():")
print("          avg[key] /= len(weights)          # ignores clients 1..K-1 entirely")
print()
print("  RIGHT (correct FedAvg):")
print("      for key in avg.keys():")
print("          for i in range(1, len(weights)):")
print("              avg[key] = avg[key] + weights[i][key]  # sum all clients")
print("          avg[key] = avg[key] / len(weights)          # then divide")
