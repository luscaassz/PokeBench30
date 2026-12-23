"""Strict, documented normalization for Showdown's 1000-turn auto-tie.
Pinned Showdown a5df8274e85b0889bf2a9b3422a08b39732374fc:
endTurn increments the internal turn before the limit check; the next public
turn is not emitted when that check terminates the battle.
"""
LIMIT_MESSAGE = '|message|It is turn 1000. You have hit the turn limit!'


def limit_evidence(audit):
    """Only accept the exact, terminal protocol sequence from the pinned rule."""
    log = audit.get('roomLog')
    if not isinstance(log, str):
        return False
    lines = log.splitlines()
    turns = [line for line in lines if line.startswith('|turn|')]
    endings = [(i, line) for i, line in enumerate(lines)
               if line == '|tie' or line.startswith('|tie|') or line.startswith('|win|')]
    markers = [i for i, line in enumerate(lines) if line == LIMIT_MESSAGE]
    if not turns or not endings or not markers:
        return False
    last_turn_index = max(i for i, line in enumerate(lines) if line.startswith('|turn|'))
    return (turns[-1] == '|turn|1000' and len(endings) == 1
            and endings[0][1] in ('|tie', '|tie|')
            and last_turn_index < markers[-1] < endings[0][0])


def validate_terminal(audit, result, client_result, client_turn):
    """Return classification; never forgive a result mismatch or other turn mismatch.
    Call after the Seed Bridge's full request/seed/team/termination validation.
    """
    data = audit['data']
    server_turn = data['turns']
    detail = (f"ticket={audit.get('request', {}).get('ticket_id')} "
              f"room={audit.get('roomid')} result={result!r}/{client_result!r} "
              f"turns={server_turn!r}/{client_turn!r}")
    if result != client_result:
        raise RuntimeError('Audit result mismatch: ' + detail)
    if server_turn == client_turn:
        return 'exact'
    if (audit.get('endType') == 'normal' and result == 'draw'
            and data.get('winner') in ('', None)
            and server_turn == 1001 and client_turn == 1000
            and limit_evidence(audit)):
        return 'turn_limit_1000'
    raise RuntimeError('Audit turn mismatch: ' + detail)
