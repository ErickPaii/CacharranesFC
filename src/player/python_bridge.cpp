#include "python_bridge.h"

#include <iostream>
#include <cstring>

#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

PythonBridge::PythonBridge()
    : M_socket(-1)
{
}

PythonBridge::~PythonBridge()
{
    closeConnection();
}

bool
PythonBridge::connectToAI(const std::string & host, int port)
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

    ssize_t sent = send(M_socket,
                        message.c_str(),
                        message.size(),
                        0);

    return sent == static_cast<ssize_t>(message.size());
}

std::string
PythonBridge::receiveDecision()
{
    if (!isConnected())
    {
        return "";
    }

    char buffer[4096];

    ssize_t received = recv(M_socket,
                            buffer,
                            sizeof(buffer) - 1,
                            0);

    if (received <= 0)
    {
        return "";
    }

    buffer[received] = '\0';

    return std::string(buffer);
}

void
PythonBridge::closeConnection()
{
    if (M_socket >= 0)
    {
        close(M_socket);
        M_socket = -1;
    }
}

bool
PythonBridge::isConnected() const
{
    return M_socket >= 0;
}
