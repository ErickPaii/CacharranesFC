#include "python_bridge.h"

#include <iostream>
#include <cstring>
#include <cerrno>

#include <sys/socket.h>
#include <sys/time.h>
#include <arpa/inet.h>
#include <unistd.h>

PythonBridge::PythonBridge()
    : M_socket(-1),
      M_recv_timeout_ms(0)
{
}

PythonBridge::~PythonBridge()
{
    closeConnection();
}

bool
PythonBridge::connectToAI(const std::string & host, int port, int recv_timeout_ms)
{
    M_socket = socket(AF_INET, SOCK_STREAM, 0);

    if (M_socket < 0)
    {
        std::cerr << "PythonBridge: error creando socket."
                  << std::endl;
        return false;
    }

    sockaddr_in server_address{};
    server_address.sin_family = AF_INET;
    server_address.sin_port = htons(port);

    if (inet_pton(AF_INET,
                  host.c_str(),
                  &server_address.sin_addr) <= 0)
    {
        std::cerr << "PythonBridge: direccion invalida."
                  << std::endl;

        closeConnection();
        return false;
    }

    if (connect(M_socket,
                reinterpret_cast<sockaddr *>(&server_address),
                sizeof(server_address)) < 0)
    {
        std::cerr << "PythonBridge: no se pudo conectar con Python."
                  << std::endl;

        closeConnection();
        return false;
    }

    // Timeout de lectura: si el servidor de IA tarda o se cuelga, recv()
    // deja de bloquear el ciclo del jugador y devolvemos "" (el jugador
    // sigue con la logica de HELIOS para ese ciclo).
    M_recv_timeout_ms = recv_timeout_ms;
    if (M_recv_timeout_ms > 0)
    {
        timeval tv{};
        tv.tv_sec = M_recv_timeout_ms / 1000;
        tv.tv_usec = (M_recv_timeout_ms % 1000) * 1000;
        if (setsockopt(M_socket, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) < 0)
        {
            std::cerr << "PythonBridge: no se pudo fijar SO_RCVTIMEO (se usa bloqueante)."
                      << std::endl;
        }
    }

    M_recv_buffer.clear();

    std::cout << "PythonBridge: conectado con la IA."
              << std::endl;

    return true;
}

bool
PythonBridge::sendState(const std::string & state)
{
    if (!isConnected())
    {
        return false;
    }

    std::string message = state + "\n";

    // send() puede escribir menos bytes de los pedidos: reintentamos hasta
    // enviar el mensaje completo o detectar un error de conexion.
    size_t total_sent = 0;
    while (total_sent < message.size())
    {
        ssize_t sent = send(M_socket,
                            message.c_str() + total_sent,
                            message.size() - total_sent,
                            0);

        if (sent <= 0)
        {
            return false;
        }

        total_sent += static_cast<size_t>(sent);
    }

    return true;
}

std::string
PythonBridge::receiveDecision()
{
    if (!isConnected())
    {
        return "";
    }

    char buffer[4096];

    // TCP es un stream: una linea del servidor puede llegar partida en varios
    // recv, o pueden venir varias lineas pegadas. Acumulamos en M_recv_buffer
    // y solo devolvemos cuando tenemos una linea completa (hasta '\n'). El
    // sobrante queda guardado para la siguiente llamada, evitando que las
    // respuestas se corran entre jugadas (desincronizacion send/recv).
    for (;;)
    {
        std::string::size_type nl = M_recv_buffer.find('\n');
        if (nl != std::string::npos)
        {
            std::string linea = M_recv_buffer.substr(0, nl);
            M_recv_buffer.erase(0, nl + 1);
            return linea;
        }

        ssize_t received = recv(M_socket,
                                buffer,
                                sizeof(buffer) - 1,
                                0);

        if (received > 0)
        {
            M_recv_buffer.append(buffer, static_cast<size_t>(received));
            continue;
        }

        if (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
        {
            // Timeout: el servidor no respondio a tiempo. No perdemos lo ya
            // acumulado; el jugador usa HELIOS este ciclo y reintenta luego.
            return "";
        }

        // received == 0 (conexion cerrada) o error real: cerramos.
        closeConnection();
        return "";
    }
}

void
PythonBridge::closeConnection()
{
    if (M_socket >= 0)
    {
        close(M_socket);
        M_socket = -1;
    }
    M_recv_buffer.clear();
}

bool
PythonBridge::isConnected() const
{
    return M_socket >= 0;
}
