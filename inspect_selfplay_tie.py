"""Inspect and verify the original failed battle, without modifying any file."""
import argparse,json,re
from reproducibility.seed_bridge import BRIDGE_DIR,read_audit
from selfplay_audit_v2 import validate_terminal
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('ticket');p.add_argument('--client-turn',type=int,required=True)
a=p.parse_args()
if not re.fullmatch(r'[0-9a-f]{32}',a.ticket):p.error('Invalid ticket ID')
path=BRIDGE_DIR/f'audit_{a.ticket}.json'
raw=json.loads(path.read_text(encoding='utf-8'))
request=raw['request']
if request['ticket_id']!=a.ticket:raise RuntimeError('Ticket mismatch')
audit=read_audit(request);data=audit['data']
print('Room:',audit.get('roomid'),'Format:',request['format'],'End type:',audit['endType'],'Winner:',repr(data['winner']),'Server turn:',data['turns'])
print('Last protocol lines:')
print('\n'.join(audit['roomLog'].splitlines()[-30:]))
if data['winner']:raise RuntimeError('Not a tie')
mode=validate_terminal(audit,'draw','draw',a.client_turn)
print('AUDIT PASS:',mode)
