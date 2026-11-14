#ifndef PYTHON_BRIDGE_H
#define PYTHON_BRIDGE_H

#include <string>

class PythonBridge
{
private:
    int M_socket;

public:
    PythonBridge();

    ~PythonBridge();

    bool connectToAI(const std::string & host, int port);

    bool sendState(const std::string & state);

    std::string receiveDecision();

    void closeConnection();

    bool isConnected() const;
};

#endif
