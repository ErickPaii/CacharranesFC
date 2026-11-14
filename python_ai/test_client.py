import socket
import json

HOST = "127.0.0.1"
PORT = 5000

estado = {
    "ball_x": 12.4,
    "ball_y": -3.2,
    "player_x": 8.1,
    "player_y": -2.7,
    "opponent_distance": 4.3,
    "teammate_distance": 7.2
}

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
    client.connect((HOST, PORT))

    mensaje = json.dumps(estado) + "\n"
    client.sendall(mensaje.encode("utf-8"))

    respuesta = client.recv(4096)

    print("Respuesta de la IA:")
    print(respuesta.decode("utf-8"))
