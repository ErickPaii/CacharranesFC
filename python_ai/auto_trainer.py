"""
Trainer automatico: fuerza periodicamente el modo de juego a play_on,
para poder entrenar sin arrastrar el balon manualmente en el monitor.
"""
import socket
import time

HOST = "127.0.0.1"
PORT = 6001  # server::coach_port

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(2.0)

mensaje_init = "(init (version 18))"
sock.sendto(mensaje_init.encode(), (HOST, PORT))

data, servidor_addr = sock.recvfrom(4096)
print(f"Registro: {data.decode()}")
puerto_real = servidor_addr[1]

sock.sendto(b"(eye on)", (HOST, puerto_real))

print("Trainer automatico activo. Forzando play_on periodicamente...")

ultimo_forzado = 0

while True:
    try:
        data, _ = sock.recvfrom(4096)
    except socket.timeout:
        pass
    except KeyboardInterrupt:
        print("Trainer detenido.")
        break

    ahora = time.time()
    if ahora - ultimo_forzado > 3.0:
        sock.sendto(b"(change_mode play_on)", (HOST, puerto_real))
        ultimo_forzado = ahora
