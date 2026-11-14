import sys

print("CacharranesFC AI iniciada", flush=True)

for line in sys.stdin:
    line = line.strip()

    if not line:
        continue

    print(f"Python recibió: {line}", flush=True)

    if line == "ball":
        print("DECISION: SHOOT", flush=True)
    elif line == "enemy":
        print("DECISION: PASS", flush=True)
    else:
        print("DECISION: MOVE", flush=True)
