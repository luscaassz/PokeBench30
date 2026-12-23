"""Strict extension for Gen I no-progress ties, pinned Showdown a5df8274."""
from curriculum_audit import validate_terminal as validate_v1

GEN1_MARKER = '|-message|This battle cannot progress. Endless Battle Clause activated!'


def endless_evidence(audit, client_turn):
    log = audit.get('roomLog')
    if not isinstance(log, str):
        return False
    lines = log.splitlines()
    turns = [(i, l) for i, l in enumerate(lines) if l.startswith('|turn|')]
    endings = [(i, l) for i, l in enumerate(lines)
               if l == '|tie' or l.startswith('|tie|') or l.startswith('|win|')]
    markers = [i for i, l in enumerate(lines) if l == GEN1_MARKER]
    return bool(turns and len(endings) == 1 and len(markers) == 1
                and turns[-1][1] == f'|turn|{client_turn}'
                and endings[0][1] in ('|tie', '|tie|')
                and turns[-1][0] < markers[0] < endings[0][0])


def validate_terminal(audit, result, client_result, client_turn):
    data = audit['data']
    if (audit.get('request', {}).get('format') == 'gen1randombattle'
            and audit.get('endType') == 'normal'
            and result == client_result == 'draw'
            and data.get('winner') in ('', None)
            and type(client_turn) is int and 0 <= client_turn <= 1000
            and type(data.get('turns')) is int and data['turns'] == client_turn + 1
            and endless_evidence(audit, client_turn)):
        return 'gen1_endless_battle'
    return validate_v1(audit, result, client_result, client_turn)
