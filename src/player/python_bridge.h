#ifndef PYTHON_BRIDGE_H
#define PYTHON_BRIDGE_H

#include <string>

class PythonBridge
{
private:
    int M_socket;

    //! host y puerto guardados para poder reconectar tras un timeout.
    std::string M_host;
    int M_port;

    //! acumulador de bytes recibidos pero aun no consumidos.
    //! TCP es un stream: un recv puede traer medio mensaje o varios pegados,
    //! asi que guardamos el sobrante hasta completar una linea ('\n').
    std::string M_recv_buffer;

    //! timeout de lectura en milisegundos (0 = sin timeout / bloqueante).
    int M_recv_timeout_ms;

    //! true si la ultima receiveDecision expiro por timeout. El cliente lo
    //! consulta para avisar al servidor ("timeout_previo") en la consulta
    //! siguiente, de modo que el servidor descarte la jugada pendiente.
    bool M_timeout_previo;

    //! total de timeouts desde que arranco el jugador (metrica).
    long M_timeouts_totales;

    //! aplica SO_RCVTIMEO al socket actual segun M_recv_timeout_ms.
    void aplicarTimeout();

public:
    PythonBridge();

    ~PythonBridge();

    //! Conecta al servidor de IA. recv_timeout_ms limita cuanto espera
    //! receiveDecision antes de rendirse (y dejar que el jugador use HELIOS).
    bool connectToAI(const std::string & host, int port, int recv_timeout_ms = 50);

    //! Reabre la conexion al mismo host/puerto guardados en connectToAI.
    //! Se usa tras un timeout para botar cualquier respuesta tardia que
    //! quedaria en el socket y desincronizaria las consultas siguientes.
    bool reconnect();

    bool sendState(const std::string & state);

    //! Devuelve una decision completa (una linea terminada en '\n', sin el '\n'),
    //! o "" si no hay mensaje completo, hubo timeout o se corto la conexion.
    //! Si expira el timeout, cierra y reconecta el socket para descartar la
    //! respuesta tardia, y marca timeoutPrevio() hasta la siguiente consulta.
    std::string receiveDecision();

    void closeConnection();

    bool isConnected() const;

    //! true si la ultima lectura expiro por timeout (y se reconecto).
    bool timeoutPrevio() const { return M_timeout_previo; }

    //! el cliente lo llama al enviar una consulta que ya avisa "timeout_previo".
    void limpiarTimeoutPrevio() { M_timeout_previo = false; }

    //! total acumulado de timeouts (para el resumen por stderr).
    long timeoutsTotales() const { return M_timeouts_totales; }
};

#endif
