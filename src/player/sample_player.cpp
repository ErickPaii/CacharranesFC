// -*-c++-*-

/*
 *Copyright:

 Copyright (C) Hidehisa AKIYAMA

 This code is free software; you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation; either version 3, or (at your option)
 any later version.

 This code is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.

 You should have received a copy of the GNU General Public License
 along with this code; see the file COPYING.  If not, write to
 the Free Software Foundation, 675 Mass Ave, Cambridge, MA 02139, USA.

 *EndCopyright:
 */

/////////////////////////////////////////////////////////////////////

#ifdef HAVE_CONFIG_H
#include <config.h>
#endif

#include <nlohmann/json.hpp>

#include "basic_actions/body_smart_kick.h"
#include "basic_actions/body_dribble2008.h"
#include "basic_actions/body_hold_ball2008.h"
#include "basic_actions/neck_scan_field.h"
#include "planner/body_force_shoot.h"

#include "sample_player.h"

#include "strategy.h"
#include "field_analyzer.h"

#include "action_chain_holder.h"
#include "sample_field_evaluator.h"

#include "soccer_role.h"

#include "sample_communication.h"
#include "keepaway_communication.h"
#include "sample_freeform_message_parser.h"

#include "bhv_penalty_kick.h"
#include "bhv_set_play.h"
#include "bhv_set_play_kick_in.h"
#include "bhv_set_play_indirect_free_kick.h"

#include "bhv_custom_before_kick_off.h"
#include "bhv_strict_check_shoot.h"
#include "strict_check_pass_generator.h"

#include "view_tactical.h"

#include "intention_receive.h"

#include "basic_actions/basic_actions.h"
#include "basic_actions/bhv_emergency.h"
#include "basic_actions/body_go_to_point.h"
#include "basic_actions/body_intercept.h"
#include "basic_actions/body_kick_one_step.h"
#include "basic_actions/neck_scan_field.h"
#include "basic_actions/neck_turn_to_ball_or_scan.h"
#include "basic_actions/view_synch.h"
#include "basic_actions/kick_table.h"

#include <rcsc/formation/formation.h>
#include <rcsc/player/intercept_table.h>
#include <rcsc/player/say_message_builder.h>
#include <rcsc/player/audio_sensor.h>

#include <rcsc/common/abstract_client.h>
#include <rcsc/common/logger.h>
#include <rcsc/common/server_param.h>
#include <rcsc/common/player_param.h>
#include <rcsc/common/audio_memory.h>
#include <rcsc/common/say_message_parser.h>

#include <rcsc/param/param_map.h>
#include <rcsc/param/cmd_line_parser.h>

#include <iostream>
#include <algorithm>
#include <sstream>
#include <string>
#include <cstdlib>

using namespace rcsc;

namespace {

// Lectura de opciones por variable de entorno, para ajustar el equipo en el
// torneo sin recompilar. start.sh hereda el entorno de quien lo lanza.
bool
rl_env_flag( const char * nombre, bool por_defecto )
{
    const char * v = std::getenv( nombre );
    if ( ! v || ! *v ) return por_defecto;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 's' || v[0] == 'S';
}

double
rl_env_double( const char * nombre, double por_defecto )
{
    const char * v = std::getenv( nombre );
    if ( ! v || ! *v ) return por_defecto;
    char * fin = nullptr;
    const double x = std::strtod( v, &fin );
    return ( fin != v ) ? x : por_defecto;
}

}

/*-------------------------------------------------------------------*/
/*!

 */
SamplePlayer::SamplePlayer()
    : PlayerAgent(),
      M_python_bridge(),
      M_communication()
{
    M_field_evaluator = createFieldEvaluator();
    M_action_generator = createActionGenerator();

    std::shared_ptr< AudioMemory > audio_memory( new AudioMemory );

    M_worldmodel.setAudioMemory( audio_memory );

    //
    // set communication message parser
    //
    addSayMessageParser( new BallMessageParser( audio_memory ) );
    addSayMessageParser( new PassMessageParser( audio_memory ) );
    addSayMessageParser( new InterceptMessageParser( audio_memory ) );
    addSayMessageParser( new GoalieMessageParser( audio_memory ) );
    addSayMessageParser( new GoalieAndPlayerMessageParser( audio_memory ) );
    addSayMessageParser( new OffsideLineMessageParser( audio_memory ) );
    addSayMessageParser( new DefenseLineMessageParser( audio_memory ) );
    addSayMessageParser( new WaitRequestMessageParser( audio_memory ) );
    addSayMessageParser( new PassRequestMessageParser( audio_memory ) );
    addSayMessageParser( new DribbleMessageParser( audio_memory ) );
    addSayMessageParser( new BallGoalieMessageParser( audio_memory ) );
    addSayMessageParser( new OnePlayerMessageParser( audio_memory ) );
    addSayMessageParser( new TwoPlayerMessageParser( audio_memory ) );
    addSayMessageParser( new ThreePlayerMessageParser( audio_memory ) );
    addSayMessageParser( new SelfMessageParser( audio_memory ) );
    addSayMessageParser( new TeammateMessageParser( audio_memory ) );
    addSayMessageParser( new OpponentMessageParser( audio_memory ) );
    addSayMessageParser( new BallPlayerMessageParser( audio_memory ) );
    addSayMessageParser( new StaminaMessageParser( audio_memory ) );
    addSayMessageParser( new RecoveryMessageParser( audio_memory ) );

    // addSayMessageParser( new FreeMessageParser< 9 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 8 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 7 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 6 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 5 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 4 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 3 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 2 >( audio_memory ) );
    // addSayMessageParser( new FreeMessageParser< 1 >( audio_memory ) );

    //
    // set freeform message parser
    //
    addFreeformMessageParser( new OpponentPlayerTypeMessageParser( M_worldmodel ) );

    //
    // set communication planner
    //
    M_communication = Communication::Ptr( new SampleCommunication() );
}

/*-------------------------------------------------------------------*/
/*!

 */
SamplePlayer::~SamplePlayer()
{

}

/*-------------------------------------------------------------------*/
/*!

 */
bool
SamplePlayer::initImpl( CmdLineParser & cmd_parser )
{
    bool result = PlayerAgent::initImpl( cmd_parser );

    // read additional options
    result &= Strategy::instance().init( cmd_parser );

    rcsc::ParamMap my_params( "Additional options" );
#if 0
    std::string param_file_path = "params";
    param_map.add()
        ( "param-file", "", &param_file_path, "specified parameter file" );
#endif

    cmd_parser.parse( my_params );

    if ( cmd_parser.count( "help" ) > 0 )
    {
        my_params.printHelp( std::cout );
        return false;
    }

    if ( cmd_parser.failed() )
    {
        std::cerr << "player: ***WARNING*** detected unsuppprted options: ";
        cmd_parser.print( std::cerr );
        std::cerr << std::endl;
    }

    if ( ! result )
    {
        return false;
    }

    if ( ! Strategy::instance().read( config().configDir() ) )
    {
        std::cerr << "***ERROR*** Failed to read team strategy." << std::endl;
        return false;
    }

    if ( KickTable::instance().read( config().configDir() + "/kick-table" ) )
{
    std::cerr << "Loaded the kick table: ["
              << config().configDir() << "/kick-table]"
              << std::endl;
}

//
// connect to Python AI
//
if ( ! M_python_bridge.connectToAI( "127.0.0.1", 5000 ) )
{
    std::cerr << "PythonBridge: failed to connect to AI."
              << std::endl;
}
else
{
    std::cout << "PythonBridge: AI connection established."
              << std::endl;
}

return true;
}

/*-------------------------------------------------------------------*/
/*!
  main decision
  virtual method in super class
*/
void
SamplePlayer::actionImpl()
{
//
// Intervención RL v2: la red elige una habilidad y HELIOS la ejecuta
//
const bool RL_TODOS_LOS_DE_CAMPO = true;    // true = los 10 de campo usan la IA

// Zona de seguridad: la red nunca entreno con el balon en el tercio propio
// (solo ha visto jugadas en campo rival). Ahi un fallo se paga con gol en
// contra, asi que dejamos que HELIOS decida. Se mide en coordenadas del propio
// campo: x_propio < RL_ZONA_SEGURA_X significa "en mi tercio defensivo".
// Poner RL_ZONA_SEGURA_X muy negativo (p.ej. -60) desactiva la zona.
const double RL_ZONA_SEGURA_X = -25.0;

// Repliegue por cansancio (variable de entorno RL_STAMINA_MIN): si la stamina
// baja de este valor, decide HELIOS. La stamina maxima tipica es 8000.
// 0 = desactivado (default).
static const double RL_STAMINA_MIN = rl_env_double( "RL_STAMINA_MIN", 0.0 );

// Tiro (RL_TIRO_HELIOS, default 1): cuando la red elige 'tirar', primero se usa
// el tiro de HELIOS (Bhv_StrictCheckShoot), que busca el mejor rumbo evitando al
// portero. Antes se usaba solo Body_ForceShoot, que apunta SIEMPRE al centro
// del arco, donde esta el portero. Si HELIOS no encuentra rumbo, se usa
// Body_ForceShoot igual que antes. RL_TIRO_HELIOS=0 vuelve al tiro viejo.
static const bool RL_TIRO_HELIOS = rl_env_flag( "RL_TIRO_HELIOS", true );

// Esfuerzo al conducir (RL_DASH_HELIOS, default 0): la conduccion iba siempre a
// potencia maxima. Con 1, usa la potencia que HELIOS usa para correr sin balon
// (Strategy::get_normal_dash_power), que baja el ritmo cuando la stamina cae,
// con un piso que no vacia mas la stamina. Pensado para partidos con cansancio.
static const bool RL_DASH_HELIOS = rl_env_flag( "RL_DASH_HELIOS", false );

// Pases (RL_PASES_HELIOS, default 1): se envian a Python los pases que el
// planificador de HELIOS (StrictCheckPassGenerator) considera seguros, con su
// punto de recepcion y su velocidad. Python decide si los usa (PASES_HELIOS).
static const bool RL_PASES_HELIOS = rl_env_flag( "RL_PASES_HELIOS", true );

// Metrica: cuantos tiros salieron con el rumbo de HELIOS y cuantos al centro.
static long s_tiros_helios = 0;
static long s_tiros_centro = 0;
{
    const int mi_unum = world().self().unum();
    const bool rl_por_rol = ( mi_unum != 1 )
                            && ( RL_TODOS_LOS_DE_CAMPO || ( mi_unum >= 7 && mi_unum <= 11 ) );

    if ( world().gameMode().type() == rcsc::GameMode::PlayOn
         && world().self().isKickable() )
    {
        int nuestro_marcador, marcador_rival;
        if ( world().ourSide() == rcsc::LEFT )
        {
            nuestro_marcador = world().gameMode().scoreLeft();
            marcador_rival   = world().gameMode().scoreRight();
        }
        else
        {
            nuestro_marcador = world().gameMode().scoreRight();
            marcador_rival   = world().gameMode().scoreLeft();
        }
        const int ciclo = static_cast< int >( world().time().cycle() );

        // x del balon en "mi campo": negativa cerca de mi arco, positiva cerca
        // del rival, sin importar el lado en el que juegue el equipo.
        // El WorldModel de librcsc ya normaliza las coordenadas: el equipo propio
        // siempre ataca hacia +x, juegue en el lado que juegue (HELIOS compara
        // ball().pos().x < -36 sin mirar el lado). La version anterior invertia
        // la x cuando jugabamos del lado derecho, lo que daba la zona segura al
        // reves: IA apagada en ataque y encendida en defensa.
        const double x_balon_propio = world().ball().pos().x;
        const bool en_zona_segura = ( x_balon_propio < RL_ZONA_SEGURA_X );
        const double mi_stamina = world().self().stamina();
        const bool sin_fuerzas = ( RL_STAMINA_MIN > 0.0 && mi_stamina < RL_STAMINA_MIN );
        const bool rl_habilitado = rl_por_rol && ! en_zona_segura && ! sin_fuerzas;

        // --- Instrumentacion por jugador (no cambia comportamiento) ---
        // Cada jugador es un proceso aparte, asi que estos 'static' son
        // por-jugador. Contamos, de las veces que tuvo el balon pateable:
        //   consultas_ia      = uso la IA (rl_habilitado)
        //   desviadas_zona    = su rol permitia IA pero la zona segura lo mando a HELIOS
        // Cada jugador imprime su resumen por stderr cada ~60 s (600 ciclos).
        {
            static long s_consultas_ia = 0;
            static long s_desviadas_zona = 0;
            static long s_desviadas_cansancio = 0;
            static double s_stamina_min = 1e9;
            static int  s_ultimo_reporte_j = -10000;
            if ( mi_stamina < s_stamina_min ) s_stamina_min = mi_stamina;
            if ( rl_habilitado )
            {
                ++s_consultas_ia;
            }
            else if ( rl_por_rol && en_zona_segura )
            {
                ++s_desviadas_zona;
            }
            else if ( rl_por_rol && sin_fuerzas )
            {
                ++s_desviadas_cansancio;
            }
            if ( ciclo - s_ultimo_reporte_j >= 600 )
            {
                s_ultimo_reporte_j = ciclo;
                std::cerr << "[IA-JUGADOR] unum=" << mi_unum
                          << " consultas_ia=" << s_consultas_ia
                          << " desviadas_zona_segura=" << s_desviadas_zona
                          << " desviadas_cansancio=" << s_desviadas_cansancio
                          << " stamina=" << static_cast< int >( mi_stamina )
                          << " stamina_min=" << static_cast< int >( s_stamina_min )
                          << " tiros_helios=" << s_tiros_helios
                          << " tiros_centro=" << s_tiros_centro
                          << std::endl;
            }
        }

        if ( rl_habilitado )
        {
            // Resumen de timeouts cada ~60 s (600 ciclos). Lo imprime solo el
            // jugador 7 para no duplicar la linea por cada jugador con IA.
            if ( mi_unum == 7 )
            {
                static int s_ultimo_resumen = -10000;
                if ( ciclo - s_ultimo_resumen >= 600 )
                {
                    s_ultimo_resumen = ciclo;
                    std::cerr << "[BRIDGE] ciclo=" << ciclo
                              << " timeouts_acumulados(j7)=" << M_python_bridge.timeoutsTotales()
                              << std::endl;
                }
            }

            nlohmann::json estado_json;
            estado_json["jugador"] = mi_unum;
            estado_json["jugador_x"] = world().self().pos().x;
            estado_json["jugador_y"] = world().self().pos().y;
            estado_json["body_angle"] = world().self().body().degree();
            estado_json["pelota_x"] = world().ball().pos().x;
            estado_json["pelota_y"] = world().ball().pos().y;
            estado_json["pelota_vx"] = world().ball().vel().x;
            estado_json["pelota_vy"] = world().ball().vel().y;
            estado_json["ciclo"] = ciclo;
            estado_json["nuestro_marcador"] = nuestro_marcador;
            estado_json["marcador_rival"] = marcador_rival;
            // Solo metrica: el servidor la registra pero NO entra al vector de
            // estado (son 29 valores; cambiarlo invalidaria el modelo).
            estado_json["stamina"] = mi_stamina;

            nlohmann::json companeros_arr = nlohmann::json::array();
            for ( const auto & t : world().teammates() )
            {
                if ( ! t ) continue;
                companeros_arr.push_back( { {"unum", t->unum()}, {"x", t->pos().x}, {"y", t->pos().y} } );
            }
            estado_json["companeros"] = companeros_arr;

            nlohmann::json rivales_arr = nlohmann::json::array();
            for ( const auto & o : world().opponents() )
            {
                if ( ! o ) continue;
                rivales_arr.push_back( { {"x", o->pos().x}, {"y", o->pos().y} } );
            }
            estado_json["rivales"] = rivales_arr;

            // Pases que HELIOS da por seguros: punto de recepcion (adelantado
            // a donde va a estar el receptor), velocidad de salida, y ya
            // descartados los que un rival alcanza antes que el balon.
            if ( RL_PASES_HELIOS )
            {
                nlohmann::json pases_arr = nlohmann::json::array();
                const auto & cursos = StrictCheckPassGenerator::instance().courses( world() );
                for ( const auto & c : cursos )
                {
                    if ( ! c ) continue;
                    if ( pases_arr.size() >= 150 ) break;
                    pases_arr.push_back( { {"unum", c->targetPlayerUnum()},
                                           {"x", c->targetPoint().x},
                                           {"y", c->targetPoint().y},
                                           {"v", c->firstBallSpeed()} } );
                }
                estado_json["pases_helios"] = pases_arr;
            }

            // Si la consulta anterior de este jugador expiro por timeout,
            // avisamos al servidor para que descarte la jugada pendiente y no
            // la cierre con un estado siguiente que no le corresponde.
            if ( M_python_bridge.timeoutPrevio() )
            {
                estado_json["timeout_previo"] = 1;
                M_python_bridge.limpiarTimeoutPrevio();
            }

            bool rl_actuo = false;

            if ( M_python_bridge.sendState( estado_json.dump() ) )
            {
                const std::string respuesta_str = M_python_bridge.receiveDecision();
                try
                {
                    nlohmann::json decision = nlohmann::json::parse( respuesta_str );
                    const std::string accion = decision.value( "accion", "helios" );
                    const double tx = decision.value( "x", 0.0 );
                    const double ty = decision.value( "y", 0.0 );
                    const double v  = decision.value( "velocidad", 1.0 );

                    if ( accion == "tirar" )
                    {
                        if ( RL_TIRO_HELIOS && Bhv_StrictCheckShoot().execute( this ) )
                        {
                            rl_actuo = true;
                            ++s_tiros_helios;
                        }
                        else
                        {
                            rl_actuo = Body_ForceShoot().execute( this );
                            ++s_tiros_centro;
                        }
                    }
                    else if ( accion == "pase_seguro" || accion == "pase_adelante" )
                    {
                        rl_actuo = Body_SmartKick( rcsc::Vector2D( tx, ty ), v, v * 0.96, 3 ).execute( this );
                    }
                    else if ( accion == "conducir" )
                    {
                        double potencia = rcsc::ServerParam::i().maxDashPower();
                        if ( RL_DASH_HELIOS )
                        {
                            potencia = Strategy::get_normal_dash_power( world() );
                            if ( ! world().self().staminaModel().capacityIsEmpty() )
                            {
                                // piso: la potencia que la stamina recupera por
                                // ciclo, para no conducir casi parado
                                const double equilibrio = world().self().playerType().staminaIncMax()
                                                          * world().self().recovery();
                                potencia = std::max( potencia,
                                                     std::min( equilibrio,
                                                               rcsc::ServerParam::i().maxDashPower() ) );
                            }
                        }
                        rl_actuo = Body_Dribble2008( rcsc::Vector2D( tx, ty ), 1.0,
                                                     potencia, 2 ).execute( this );
                    }
                    else if ( accion == "proteger" )
                    {
                        rl_actuo = Body_HoldBall2008().execute( this );
                    }

                    if ( rl_actuo )
                    {
                        std::cout << ">>> RL " << accion << std::endl;
                    }
                }
                catch ( const nlohmann::json::exception & e )
                {
                    std::cerr << "JSON invalido de Python: " << e.what() << std::endl;
                }
            }

            if ( rl_actuo )
            {
                this->setNeckAction( new Neck_ScanField() );
                return;
            }
            // si Python falló o la habilidad no se pudo ejecutar, sigue HELIOS normal
        }
        else
        {
            // Observador: solo avisa que este jugador tocó el balón y sigue con HELIOS
            static int s_ultimo_obs = -100;
            if ( ciclo - s_ultimo_obs >= 5 )
            {
                s_ultimo_obs = ciclo;
                nlohmann::json obs;
                obs["observador"] = 1;
                obs["jugador"] = mi_unum;
                obs["ciclo"] = ciclo;
                obs["pelota_x"] = world().ball().pos().x;
                obs["pelota_y"] = world().ball().pos().y;
                obs["nuestro_marcador"] = nuestro_marcador;
                obs["marcador_rival"] = marcador_rival;
                // Propaga timeout_previo tambien por la via observador (p.ej.
                // si el jugador entro a zona segura justo despues de un timeout),
                // para que el servidor descarte la jugada pendiente de este jugador.
                if ( M_python_bridge.timeoutPrevio() )
                {
                    obs["timeout_previo"] = 1;
                    M_python_bridge.limpiarTimeoutPrevio();
                }
                if ( M_python_bridge.sendState( obs.dump() ) )
                {
                    M_python_bridge.receiveDecision();   // respuesta ignorada
                }
            }
        }
    }
}

if ( this->audioSensor().trainerMessageTime() == world().time() )
{
        std::cerr << world().ourTeamName() << ' ' << world().self().unum()
                  << ' ' << world().time()
                  << " receive trainer message["
                  << this->audioSensor().trainerMessage() << ']'
                  << std::endl;
    }


    //
    // update strategy and analyzer
    //
    Strategy::instance().update( world() );
    FieldAnalyzer::instance().update( world() );

    //
    // prepare action chain
    //
    M_field_evaluator = createFieldEvaluator();
    M_action_generator = createActionGenerator();

    ActionChainHolder::instance().setFieldEvaluator( M_field_evaluator );
    ActionChainHolder::instance().setActionGenerator( M_action_generator );

    //
    // special situations (tackle, objects accuracy, intention...)
    //
    if ( doPreprocess() )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": preprocess done" );
        return;
    }

    //
    // update action chain
    //
    ActionChainHolder::instance().update( world() );


    //
    // create current role
    //
    SoccerRole::Ptr role_ptr;
    {
        role_ptr = Strategy::i().createRole( world().self().unum(), world() );

        if ( ! role_ptr )
        {
            std::cerr << config().teamName() << ": "
                      << world().self().unum()
                      << " Error. Role is not registerd.\nExit ..."
                      << std::endl;
            M_client->setServerAlive( false );
            return;
        }
    }


    //
    // override execute if role accept
    //
    if ( role_ptr->acceptExecution( world() ) )
    {
        role_ptr->execute( this );
        return;
    }


    //
    // play_on mode
    //
    if ( world().gameMode().type() == GameMode::PlayOn )
    {
        role_ptr->execute( this );
        return;
    }


    //
    // penalty kick mode
    //
    if ( world().gameMode().isPenaltyKickMode() )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": penalty kick" );
        Bhv_PenaltyKick().execute( this );
        return;
    }

    //
    // other set play mode
    //
    Bhv_SetPlay().execute( this );
}

/*-------------------------------------------------------------------*/
/*!

 */
void
SamplePlayer::handleActionStart()
{

}

/*-------------------------------------------------------------------*/
/*!

 */
void
SamplePlayer::handleActionEnd()
{
    if ( world().self().posValid() )
    {
#if 0
        const ServerParam & SP = ServerParam::i();
        //
        // inside of pitch
        //

        // top,lower
        debugClient().addLine( Vector2D( world().ourOffenseLineX(),
                                         -SP.pitchHalfWidth() ),
                               Vector2D( world().ourOffenseLineX(),
                                         -SP.pitchHalfWidth() + 3.0 ) );
        // top,lower
        debugClient().addLine( Vector2D( world().ourDefenseLineX(),
                                         -SP.pitchHalfWidth() ),
                               Vector2D( world().ourDefenseLineX(),
                                         -SP.pitchHalfWidth() + 3.0 ) );

        // bottom,upper
        debugClient().addLine( Vector2D( world().theirOffenseLineX(),
                                         +SP.pitchHalfWidth() - 3.0 ),
                               Vector2D( world().theirOffenseLineX(),
                                         +SP.pitchHalfWidth() ) );
        //
        debugClient().addLine( Vector2D( world().offsideLineX(),
                                         world().self().pos().y - 15.0 ),
                               Vector2D( world().offsideLineX(),
                                         world().self().pos().y + 15.0 ) );

        // outside of pitch

        // top,upper
        debugClient().addLine( Vector2D( world().ourOffensePlayerLineX(),
                                         -SP.pitchHalfWidth() - 3.0 ),
                               Vector2D( world().ourOffensePlayerLineX(),
                                         -SP.pitchHalfWidth() ) );
        // top,upper
        debugClient().addLine( Vector2D( world().ourDefensePlayerLineX(),
                                         -SP.pitchHalfWidth() - 3.0 ),
                               Vector2D( world().ourDefensePlayerLineX(),
                                         -SP.pitchHalfWidth() ) );
        // bottom,lower
        debugClient().addLine( Vector2D( world().theirOffensePlayerLineX(),
                                         +SP.pitchHalfWidth() ),
                               Vector2D( world().theirOffensePlayerLineX(),
                                         +SP.pitchHalfWidth() + 3.0 ) );
        // bottom,lower
        debugClient().addLine( Vector2D( world().theirDefensePlayerLineX(),
                                         +SP.pitchHalfWidth() ),
                               Vector2D( world().theirDefensePlayerLineX(),
                                         +SP.pitchHalfWidth() + 3.0 ) );
#else
        // top,lower
        debugClient().addLine( Vector2D( world().ourDefenseLineX(),
                                         world().self().pos().y - 2.0 ),
                               Vector2D( world().ourDefenseLineX(),
                                         world().self().pos().y + 2.0 ) );

        //
        debugClient().addLine( Vector2D( world().offsideLineX(),
                                         world().self().pos().y - 15.0 ),
                               Vector2D( world().offsideLineX(),
                                         world().self().pos().y + 15.0 ) );
#endif
    }

    //
    // ball position & velocity
    //
    dlog.addText( Logger::WORLD,
                  "WM: BALL pos=(%lf, %lf), vel=(%lf, %lf, r=%lf, ang=%lf)",
                  world().ball().pos().x,
                  world().ball().pos().y,
                  world().ball().vel().x,
                  world().ball().vel().y,
                  world().ball().vel().r(),
                  world().ball().vel().th().degree() );


    dlog.addText( Logger::WORLD,
                  "WM: SELF move=(%lf, %lf, r=%lf, th=%lf)",
                  world().self().lastMove().x,
                  world().self().lastMove().y,
                  world().self().lastMove().r(),
                  world().self().lastMove().th().degree() );

    if ( world().prevBall().rpos().isValid() )
    {
        Vector2D diff = world().ball().rpos() - world().prevBall().rpos();
        dlog.addText( Logger::WORLD,
                      "WM: BALL rpos=(%lf %lf) prev_rpos=(%lf %lf) diff=(%lf %lf)",
                  world().ball().rpos().x,
                      world().ball().rpos().y,
                      world().prevBall().rpos().x,
                      world().prevBall().rpos().y,
                      diff.x,
                      diff.y );

        Vector2D ball_move = diff + world().self().lastMove();
        Vector2D diff_vel = ball_move * ServerParam::i().ballDecay();
        dlog.addText( Logger::WORLD,
                      "---> ball_move=(%lf %lf) vel=(%lf, %lf, r=%lf, th=%lf)",
                      ball_move.x,
                      ball_move.y,
                      diff_vel.x,
                      diff_vel.y,
                      diff_vel.r(),
                      diff_vel.th().degree() );
    }
}

/*-------------------------------------------------------------------*/
/*!

 */
void
SamplePlayer::handleInitMessage()
{
    {
        // Initializing the order of penalty kickers
        std::vector< int > unum_order_pk_kickers = { 10, 9, 2, 11, 3, 4, 1, 5, 6, 7, 8 };
        M_worldmodel.setPenaltyKickTakerOrder( unum_order_pk_kickers );
    }
}

/*-------------------------------------------------------------------*/
/*!

 */
void
SamplePlayer::handleServerParam()
{
    if ( ServerParam::i().keepawayMode() )
    {
        std::cerr << "set Keepaway mode communication." << std::endl;
        M_communication = Communication::Ptr( new KeepawayCommunication() );
    }
}

/*-------------------------------------------------------------------*/
/*!

 */
void
SamplePlayer::handlePlayerParam()
{
    if ( KickTable::instance().createTables() )
    {
        std::cerr << world().teamName() << ' '
                  << world().self().unum() << ": "
                  << " KickTable created."
                  << std::endl;
    }
    else
    {
        std::cerr << world().teamName() << ' '
                  << world().self().unum() << ": "
                  << " KickTable failed..."
                  << std::endl;
        M_client->setServerAlive( false );
    }
}

/*-------------------------------------------------------------------*/
/*!

 */
void
SamplePlayer::handlePlayerType()
{

}

/*-------------------------------------------------------------------*/
/*!
  communication decision.
  virtual method in super class
*/
void
SamplePlayer::communicationImpl()
{
    if ( M_communication )
    {
        M_communication->execute( this );
    }
}

/*-------------------------------------------------------------------*/
/*!
*/
bool
SamplePlayer::doPreprocess()
{
    // check tackle expires
    // check self position accuracy
    // ball search
    // check queued intention
    // check simultaneous kick

    const WorldModel & wm = this->world();

    dlog.addText( Logger::TEAM,
                  __FILE__": (doPreProcess)" );

    //
    // freezed by tackle effect
    //
    if ( wm.self().isFrozen() )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": tackle wait. expires= %d",
                      wm.self().tackleExpires() );
        // face neck to ball
        this->setViewAction( new View_Tactical() );
        this->setNeckAction( new Neck_TurnToBallOrScan( 0 ) );
        return true;
    }

    //
    // BeforeKickOff or AfterGoal. jump to the initial position
    //
    if ( wm.gameMode().type() == GameMode::BeforeKickOff
         || wm.gameMode().type() == GameMode::AfterGoal_ )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": before_kick_off" );
        Vector2D move_point =  Strategy::i().getPosition( wm.self().unum() );
        Bhv_CustomBeforeKickOff( move_point ).execute( this );
        this->setViewAction( new View_Tactical() );
        return true;
    }

    //
    // self localization error
    //
    if ( ! wm.self().posValid() )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": invalid my pos" );
        Bhv_Emergency().execute( this ); // includes change view
        return true;
    }

    //
    // ball localization error
    //
    const int count_thr = ( wm.self().goalie()
                            ? 10
                            : 5 );
    if ( wm.ball().posCount() > count_thr
         || ( wm.gameMode().type() != GameMode::PlayOn
              && wm.ball().seenPosCount() > count_thr + 10 ) )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": search ball" );
        this->setViewAction( new View_Tactical() );
        Bhv_NeckBodyToBall().execute( this );
        return true;
    }

    //
    // set default change view
    //

    this->setViewAction( new View_Tactical() );

    //
    // check shoot chance
    //
    if ( doShoot() )
    {
        return true;
    }

    //
    // check queued action
    //
    if ( this->doIntention() )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": do queued intention" );
        return true;
    }

    //
    // check simultaneous kick
    //
    if ( doForceKick() )
    {
        return true;
    }

    //
    // check pass message
    //
    if ( doHeardPassReceive() )
    {
        return true;
    }

    return false;
}

/*-------------------------------------------------------------------*/
/*!

*/
bool
SamplePlayer::doShoot()
{
    const WorldModel & wm = this->world();

    if ( wm.gameMode().type() != GameMode::IndFreeKick_
         && wm.time().stopped() == 0
         && wm.self().isKickable()
         && Bhv_StrictCheckShoot().execute( this ) )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": shooted" );

        // reset intention
        this->setIntention( static_cast< SoccerIntention * >( 0 ) );
        return true;
    }

    return false;
}

/*-------------------------------------------------------------------*/
/*!

*/
bool
SamplePlayer::doForceKick()
{
    const WorldModel & wm = this->world();

    if ( wm.gameMode().type() == GameMode::PlayOn
         && ! wm.self().goalie()
         && wm.self().isKickable()
         && wm.kickableOpponent() )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": simultaneous kick" );
        this->debugClient().addMessage( "SimultaneousKick" );
        Vector2D goal_pos( ServerParam::i().pitchHalfLength(), 0.0 );

        if ( wm.self().pos().x > 36.0
             && wm.self().pos().absY() > 10.0 )
        {
            goal_pos.x = 45.0;
            dlog.addText( Logger::TEAM,
                          __FILE__": simultaneous kick cross type" );
        }
        Body_KickOneStep( goal_pos,
                          ServerParam::i().ballSpeedMax()
                          ).execute( this );
        this->setNeckAction( new Neck_ScanField() );
        return true;
    }

    return false;
}

/*-------------------------------------------------------------------*/
/*!

*/
bool
SamplePlayer::doHeardPassReceive()
{
    const WorldModel & wm = this->world();

    if ( wm.audioMemory().passTime() != wm.time()
         || wm.audioMemory().pass().empty()
         || wm.audioMemory().pass().front().receiver_ != wm.self().unum() )
    {

        return false;
    }

    int self_min = wm.interceptTable().selfStep();
    Vector2D intercept_pos = wm.ball().inertiaPoint( self_min );
    Vector2D heard_pos = wm.audioMemory().pass().front().receive_pos_;

    dlog.addText( Logger::TEAM,
                  __FILE__":  (doHeardPassReceive) heard_pos(%.2f %.2f) intercept_pos(%.2f %.2f)",
                  heard_pos.x, heard_pos.y,
                  intercept_pos.x, intercept_pos.y );

    if ( ! wm.kickableTeammate()
         && wm.ball().posCount() <= 1
         && wm.ball().velCount() <= 1
         && self_min < 20
         //&& intercept_pos.dist( heard_pos ) < 3.0 ) //5.0 )
         )
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": (doHeardPassReceive) intercept cycle=%d. intercept",
                      self_min );
        this->debugClient().addMessage( "Comm:Receive:Intercept" );
        Body_Intercept().execute( this );
        this->setNeckAction( new Neck_TurnToBall() );
    }
    else
    {
        dlog.addText( Logger::TEAM,
                      __FILE__": (doHeardPassReceive) intercept cycle=%d. go to receive point",
                      self_min );
        this->debugClient().setTarget( heard_pos );
        this->debugClient().addMessage( "Comm:Receive:GoTo" );
        Body_GoToPoint( heard_pos,
                    0.5,
                        ServerParam::i().maxDashPower()
                        ).execute( this );
        this->setNeckAction( new Neck_TurnToBall() );
    }

    this->setIntention( new IntentionReceive( heard_pos,
                                              ServerParam::i().maxDashPower(),
                                              0.9,
                                              5,
                                              wm.time() ) );

    return true;
}

/*-------------------------------------------------------------------*/
/*!

*/
FieldEvaluator::ConstPtr
SamplePlayer::getFieldEvaluator() const
{
    return M_field_evaluator;
}

/*-------------------------------------------------------------------*/
/*!

*/
FieldEvaluator::ConstPtr
SamplePlayer::createFieldEvaluator() const
{
    return FieldEvaluator::ConstPtr( new SampleFieldEvaluator );
}


/*-------------------------------------------------------------------*/
/*!
*/
#include "actgen_cross.h"
#include "actgen_direct_pass.h"
#include "actgen_self_pass.h"
#include "actgen_strict_check_pass.h"
#include "actgen_short_dribble.h"
#include "actgen_simple_dribble.h"
#include "actgen_shoot.h"
#include "actgen_action_chain_length_filter.h"

ActionGenerator::ConstPtr
SamplePlayer::createActionGenerator() const
{
    CompositeActionGenerator * g = new CompositeActionGenerator();

    //
    // shoot
    //
    g->addGenerator( new ActGen_RangeActionChainLengthFilter
                     ( new ActGen_Shoot(),
                       2, ActGen_RangeActionChainLengthFilter::MAX ) );

    //
    // strict check pass
    //
    g->addGenerator( new ActGen_MaxActionChainLengthFilter
                     ( new ActGen_StrictCheckPass(), 1 ) );

    //
    // cross
    //
    g->addGenerator( new ActGen_MaxActionChainLengthFilter
                     ( new ActGen_Cross(), 1 ) );

    //
    // direct pass
    //
    // g->addGenerator( new ActGen_RangeActionChainLengthFilter
    //                  ( new ActGen_DirectPass(),
    //                    2, ActGen_RangeActionChainLengthFilter::MAX ) );

    //
    // short dribble
    //
    g->addGenerator( new ActGen_MaxActionChainLengthFilter
                     ( new ActGen_ShortDribble(), 1 ) );

    //
    // self pass (long dribble)
    //
    g->addGenerator( new ActGen_MaxActionChainLengthFilter
                     ( new ActGen_SelfPass(), 1 ) );

    //
    // simple dribble
    //
    // g->addGenerator( new ActGen_RangeActionChainLengthFilter
    //                  ( new ActGen_SimpleDribble(),
    //                    2, ActGen_RangeActionChainLengthFilter::MAX ) );

    return ActionGenerator::ConstPtr( g );
}
