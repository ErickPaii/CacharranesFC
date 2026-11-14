#ifndef PYTHON_BRIDGE_H
#define PYTHON_BRIDGE_H

#include <string>

class PythonBridge
{
private:
    int M_socket;

    //! acumulador de bytes recibidos pero aun no consumidos.
    //! TCP es un stream: un recv puede traer medio mensaje o varios pegados,
    //! asi que guardamos el sobrante hasta completar una linea ('\n').
    std::string M_recv_buffer;

    //! timeout de lectura en milisegundos (0 = sin timeout / bloqueante).
    int M_recv_timeout_ms;

public:
    PythonBridge();

    ~PythonBridge();

    //! Conecta al servidor de IA. recv_timeout_ms limita cuanto espera
    //! receiveDecision antes de rendirse (y dejar que el jugador use HELIOS).
    bool connectToAI(const std::string & host, int port, int recv_timeout_ms = 80);

    bool sendState(const std::string & state);

    //! Devuelve una decision completa (una linea terminada en '\n', sin el '\n'),
    //! o "" si no hay mensaje completo, hubo timeout o se corto la conexion.
    std::string receiveDecision();

    void closeConnection();

    bool isConnected() const;
};

#endif
