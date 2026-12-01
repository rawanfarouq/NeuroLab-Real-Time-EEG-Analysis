import socket

print("Connecting to CyKit...")
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect(('127.0.0.1', 54123))
print("Connected! Waiting for data...\n")

count = 0
while count < 5:
    data = sock.recv(4096)
    print(f"--- Received chunk {count} ({len(data)} bytes) ---")
    print(f"As text: {data[:200].decode('utf-8', errors='replace')}")
    print()
    count += 1

sock.close()
print("Done!")